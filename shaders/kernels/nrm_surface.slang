// Copyright (c) 2026 CyNRM Contributors
// SPDX-License-Identifier: MIT
//
// Mode 2: NeuralSurfaceRaymarch accelerated compute sphere tracer.
// Single cynnlEvalInline call site via a unified 3-phase state machine
// (Phase 0: DDA + Over-Relaxed Sphere Trace, Phase 1: Secant/Bisection, Phase 2: 4-pt Normal)
// for fast shader compilation, compact SPIR-V, and minimal register pressure!

import cynnl;
#if defined(CYNRM_PATH_COOPVEC)
import cynnl_inline_eval_coopvec;
#endif
import cynrm;

[[vk::binding(0, 0)]] StructuredBuffer<CynrmRaymarchParams> gParams;
[[vk::binding(1, 0)]] ByteAddressBuffer gOccGrid;
[[vk::binding(2, 0)]] StructuredBuffer<float> gSceneDepth;
[[vk::binding(3, 0)]] RWStructuredBuffer<float4> gOutNormalDepth; // xyz = worldNormal, w = hitDepth
[[vk::binding(4, 0)]] RWStructuredBuffer<float4> gOutShadedMask;  // xyz = shadedRgb,   w = hitMask (0 or 1)
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> gOutSteps;

[vk::constant_id(0)] const uint kCynrmSpecHiddenWidth = 0u;
[vk::constant_id(1)] const uint kCynrmSpecOutputDim = 0u;
[vk::constant_id(2)] const uint kCynrmSpecPaddedEncodedDim = 0u;
[vk::constant_id(3)] const uint kCynrmSpecCoopVecOptimal = 2u;

#if defined(CYNRM_PATH_COOPVEC)
void cynrmCoopVecEvalWidth<int HidN>(
    CynnlInlineEvalDesc desc, CynnlInlineAddresses addrs,
    float enc[CYNNL_MAX_HIDDEN], out float outVec[CYNNL_MAX_HIDDEN])
{
    for (uint i = 0u; i < CYNNL_MAX_HIDDEN; ++i) outVec[i] = 0.0;
    bool opt = (desc.coopVecOptimalLayout != 0u);
    CynnlArrayAt<CynnlCoopLayerMeta> layers = CynnlArrayAt<CynnlCoopLayerMeta>(addrs.coopLayers);
    CynnlBytesAt wBytes = CynnlBytesAt(addrs.coopWeights);
    CynnlBytesAt bBytes = CynnlBytesAt(addrs.coopBiases);
    CynnlActivationParams ap = cynnlInlineActivationParams(desc);

    CynnlCoopLayerMeta l0 = layers[0u];
    CoopVec<half, HidN> h;
    if (desc.paddedEncodedDim <= 16u) {
        CoopVec<half, 16> x;
        [ForceUnroll] for (int i = 0; i < 16; ++i) x[i] = half(enc[i]);
        h = cynnlCoopVecLayer<16, HidN>(x, l0, 0u, 0u, 0u, opt, wBytes, bBytes, ap);
    } else {
        CoopVec<half, 32> x;
        [ForceUnroll] for (int i = 0; i < 32; ++i) x[i] = half(enc[i]);
        h = cynnlCoopVecLayer<32, HidN>(x, l0, 0u, 0u, 0u, opt, wBytes, bBytes, ap);
    }
    for (uint l = 1u; l + 1u < desc.numLayers; ++l) {
        h = cynnlCoopVecLayer<HidN, HidN>(h, layers[l], 0u, 0u, 0u, opt, wBytes, bBytes, ap);
    }
    CoopVec<half, 16> y = cynnlCoopVecLayer<HidN, 16>(h, layers[desc.numLayers - 1u], 0u, 0u, 0u, opt, wBytes, bBytes, ap);
    outVec[0] = float(y[0]);
}
#endif

float evalSdfWorld(CynrmRaymarchParams p, float3 worldPos) {
    CynnlInlineEvalDesc desc = p.inlineDesc;
    if (kCynrmSpecHiddenWidth != 0u)      desc.hiddenWidth = kCynrmSpecHiddenWidth;
    if (kCynrmSpecOutputDim != 0u)        desc.outputDim = kCynrmSpecOutputDim;
    if (kCynrmSpecPaddedEncodedDim != 0u) desc.paddedEncodedDim = kCynrmSpecPaddedEncodedDim;
    if (kCynrmSpecCoopVecOptimal <= 1u)   desc.coopVecOptimalLayout = kCynrmSpecCoopVecOptimal;

    float3 u = cynrmWorldToNorm(worldPos, p.aabbMinStyle.xyz, p.aabbMaxViewDep.xyz);
    float inVec[CYNNL_MAX_HIDDEN];
    for (uint i = 0u; i < CYNNL_MAX_HIDDEN; ++i) {
        inVec[i] = 0.0;
    }
    inVec[0] = u.x;
    inVec[1] = u.y;
    inVec[2] = u.z;

    float outVec[CYNNL_MAX_HIDDEN];
#if defined(CYNRM_PATH_DP4A)
    cynnlEvalInlineDp4a(
        desc, 0u,
        CynnlArrayAt<CynnlEncodingSliceDesc>(p.inlineAddrs.encodingSlices),
        CynnlArrayAt<CynnlGridLevelDesc>(p.inlineAddrs.gridLevels),
        CynnlBytesAt(p.inlineAddrs.encodingParamsFp16),
        CynnlArrayAt<CynnlLayerDesc>(p.inlineAddrs.mlpLayers),
        CynnlBytesAt(p.inlineAddrs.int8Weights),
        CynnlArrayAt<float>(p.inlineAddrs.int8Scales),
        CynnlArrayAt<float>(p.inlineAddrs.mlpFp32),
        inVec, outVec);
#elif defined(CYNRM_PATH_COOPVEC)
    float enc[CYNNL_MAX_HIDDEN];
    cynnlInlineEncodeFp16(
        desc, 0u,
        CynnlArrayAt<CynnlEncodingSliceDesc>(p.inlineAddrs.encodingSlices),
        CynnlArrayAt<CynnlGridLevelDesc>(p.inlineAddrs.gridLevels),
        CynnlBytesAt(p.inlineAddrs.encodingParamsFp16),
        inVec, enc);
    if (desc.hiddenWidth == 16u) {
        cynrmCoopVecEvalWidth<16>(desc, p.inlineAddrs, enc, outVec);
    } else if (desc.hiddenWidth == 32u) {
        cynrmCoopVecEvalWidth<32>(desc, p.inlineAddrs, enc, outVec);
    } else {
        cynrmCoopVecEvalWidth<64>(desc, p.inlineAddrs, enc, outVec);
    }
#else
    cynnlEvalInline(desc, 0u, p.inlineAddrs, inVec, outVec);
#endif

    return outVec[0] * p.volAmbientSdfScale.w;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void mainSurface(uint3 tid : SV_DispatchThreadID) {
    CynrmRaymarchParams p = gParams[0];
    if (tid.x >= p.width || tid.y >= p.height) {
        return;
    }

    float uvX = (float(tid.x) + 0.5) / float(p.width);
    float uvY = (float(tid.y) + 0.5) / float(p.height);
    CynrmRay ray = cynrmGenerateRay(p, uvX, uvY);

    uint idx = tid.y * p.width + tid.x;
    float maxRayT = p.camForwardFar.w;
    if ((p.flags & CYNRM_FLAG_HAS_SCENE_DEPTH) != 0u) {
        maxRayT = min(maxRayT, gSceneDepth[idx]);
    }

    float3 boxMin = p.aabbMinStyle.xyz;
    float3 boxMax = p.aabbMaxViewDep.xyz;
    float t0 = 0.0;
    float t1 = 0.0;

    bool hit = false;
    float hitT = maxRayT;
    float3 hitNormal = float3(0.0);
    uint steps = 0u;

    if (cynrmIntersectRayAabb(ray, boxMin, boxMax, p.camOriginNear.w, maxRayT, t0, t1)) {
        float omega = ((p.flags & CYNRM_FLAG_OVER_RELAX) != 0u)
            ? clamp(p.surfParams.x, 1.0, 1.6)
            : 1.0;
        float hitEps = p.surfParams.y;
        float normalEps = p.surfParams.z;
        bool useSkip = ((p.flags & CYNRM_FLAG_EMPTY_SPACE_SKIP) != 0u) && (p.occDimX > 0u);

        uint3 dims = uint3(max(p.occDimX, 1u), max(p.occDimY, 1u), max(p.occDimZ, 1u));
        float3 ext = max(boxMax - boxMin, float3(1e-8));
        float3 cellSize = ext / float3(dims);
        float3 pStart = ray.origin + ray.dir * t0;
        float3 gPos = (pStart - boxMin) / max(cellSize, float3(1e-8));

        int3 cell = clamp(int3(floor(gPos)), int3(0), int3(dims) - int3(1));
        int3 stepDir = int3(0);
        float3 tMaxAxis = float3(1e30);
        float3 tDeltaAxis = float3(1e30);

        if (useSkip) {
            for (int axis = 0; axis < 3; ++axis) {
                float d = ray.dir[axis];
                if (d > 1e-9) {
                    stepDir[axis] = 1;
                    float nextB = boxMin[axis] + float(cell[axis] + 1) * cellSize[axis];
                    tMaxAxis[axis] = (nextB - ray.origin[axis]) / d;
                    tDeltaAxis[axis] = cellSize[axis] / d;
                } else if (d < -1e-9) {
                    stepDir[axis] = -1;
                    float nextB = boxMin[axis] + float(cell[axis]) * cellSize[axis];
                    tMaxAxis[axis] = (nextB - ray.origin[axis]) / d;
                    tDeltaAxis[axis] = -cellSize[axis] / d;
                }
            }
        }

        // State machine phases:
        //   0 = sphere trace (with DDA skipping empty cells between active segments)
        //   1 = secant/bisection refinement
        //   2 = 4-point tetrahedral normal
        uint phase = 0u;
        float segStart = t0;
        float segEnd = useSkip ? t0 : t1;
        float ddaTCurr = t0;
        bool ddaDone = !useSkip;

        float t = t0;
        float prevT = t0;
        float prevRadius = 0.0;
        float prevStepLen = 0.0;

        float bisectLo = t0;
        float bisectHi = t0;
        float dLo = 0.0;
        float dHi = 0.0;
        float bisectMid = t0;
        uint bisectIter = 0u;

        uint normalIter = 0u;
        float3 normalAccum = float3(0.0);
        const float3 tetK[4] = {
            float3( 1.0, -1.0, -1.0),
            float3(-1.0, -1.0,  1.0),
            float3(-1.0,  1.0, -1.0),
            float3( 1.0,  1.0,  1.0)
        };

        uint totalBudget = p.surfaceMaxSteps + p.bisectionSteps + 8u;
        for (uint guard = 0u; guard < totalBudget; ++guard) {
            // Advance DDA whenever current active segment is exhausted in Phase 0
            if (phase == 0u) {
                while (t >= segEnd) {
                    if (ddaDone || ddaTCurr >= t1 - 1e-7) {
                        guard = totalBudget; // exit cleanly
                        break;
                    }
                    bool foundActive = false;
                    uint maxDda = dims.x + dims.y + dims.z + 8u;
                    for (uint it = 0u; it < maxDda; ++it) {
                        if (any(cell < int3(0)) || any(cell >= int3(dims))) {
                            ddaDone = true;
                            break;
                        }
                        float tNext = min(min(tMaxAxis.x, tMaxAxis.y), min(tMaxAxis.z, t1));
                        float cEnter = max(ddaTCurr, t0);
                        float cExit = min(tNext, t1);
                        uint occRaw = cynrmLoadOccRaw(gOccGrid, dims, uint3(cell));

                        ddaTCurr = tNext;
                        if (tMaxAxis.x <= tMaxAxis.y && tMaxAxis.x <= tMaxAxis.z) {
                            cell.x += stepDir.x;
                            tMaxAxis.x += tDeltaAxis.x;
                        } else if (tMaxAxis.y <= tMaxAxis.z) {
                            cell.y += stepDir.y;
                            tMaxAxis.y += tDeltaAxis.y;
                        } else {
                            cell.z += stepDir.z;
                            tMaxAxis.z += tDeltaAxis.z;
                        }
                        if (ddaTCurr >= t1 - 1e-7) {
                            ddaDone = true;
                        }

                        if (cExit > cEnter && occRaw == 0u) {
                            segStart = cEnter;
                            segEnd = cExit;
                            if (segStart > t + 1e-5) {
                                // DDA jumped across empty cells: reset over-relaxation state
                                t = segStart;
                                prevT = segStart;
                                prevRadius = 0.0;
                                prevStepLen = 0.0;
                            }
                            foundActive = true;
                            break;
                        }
                        if (ddaDone) {
                            break;
                        }
                    }
                    if (!foundActive) {
                        guard = totalBudget;
                        break;
                    }
                }
                if (guard >= totalBudget || steps >= p.surfaceMaxSteps) {
                    break;
                }
            }

            // Pick evaluation point for the SINGLE cynnlEvalInline call site
            float3 evalPos;
            if (phase == 0u) {
                evalPos = ray.origin + ray.dir * t;
            } else if (phase == 1u) {
                bisectMid = 0.5 * (bisectLo + bisectHi);
                if (dLo > 0.0 && dHi < 0.0 && (dLo - dHi) > 1e-6) {
                    float fracStep = clamp(dLo / (dLo - dHi), 0.1, 0.9);
                    bisectMid = bisectLo + (bisectHi - bisectLo) * fracStep;
                }
                evalPos = ray.origin + ray.dir * bisectMid;
            } else {
                evalPos = (ray.origin + ray.dir * hitT) + tetK[normalIter] * normalEps;
            }

            float d = evalSdfWorld(p, evalPos);

            if (phase == 0u) {
                steps += 1u;
                // Over-relaxation rollback check (Keinert et al. 2014)
                if (omega > 1.0 && prevStepLen > 0.0 && (prevRadius + abs(d) < prevStepLen)) {
                    t = prevT + prevRadius;
                    prevStepLen = 0.0;
                    prevRadius = 0.0;
                    continue;
                }
                if (d <= hitEps) {
                    bisectLo = prevT;
                    bisectHi = t;
                    dLo = (prevRadius > 0.0) ? prevRadius : max(d, 0.0);
                    dHi = d;
                    bisectIter = 0u;
                    if (p.bisectionSteps > 0u) {
                        phase = 1u;
                    } else {
                        hit = true;
                        hitT = t;
                        phase = 2u;
                        normalIter = 0u;
                    }
                    continue;
                }
                prevT = t;
                prevRadius = d;
                prevStepLen = max(d * omega, hitEps * 0.5);
                t += prevStepLen;
            } else if (phase == 1u) {
                steps += 1u;
                if (d <= 0.0) {
                    bisectHi = bisectMid;
                    dHi = d;
                } else {
                    bisectLo = bisectMid;
                    dLo = d;
                }
                bisectIter += 1u;
                if (bisectIter >= p.bisectionSteps) {
                    hit = true;
                    hitT = 0.5 * (bisectLo + bisectHi);
                    phase = 2u;
                    normalIter = 0u;
                }
            } else {
                normalAccum += tetK[normalIter] * d;
                normalIter += 1u;
                if (normalIter >= 4u) {
                    float nLen = length(normalAccum);
                    hitNormal = (nLen > 1e-7) ? (normalAccum / nLen) : float3(0.0, 1.0, 0.0);
                    break;
                }
            }
        }
    }

    if (hit && hitT <= maxRayT) {
        float3 keyLight = normalize(float3(0.55, 0.72, 0.42));
        float ndl = max(dot(hitNormal, keyLight), 0.0);
        float3 shaded = (hitNormal * 0.5 + float3(0.5)) * (0.28 + 0.72 * ndl);

        gOutNormalDepth[idx] = float4(hitNormal, hitT);
        gOutShadedMask[idx] = float4(shaded, 1.0);
    } else {
        float3 bg = cynrmEvalSkyBackground(ray.dir, p) * 0.35;
        gOutNormalDepth[idx] = float4(0.0, 0.0, 0.0, p.camForwardFar.w);
        gOutShadedMask[idx] = float4(bg, 0.0);
    }
    gOutSteps[idx] = steps;
}
