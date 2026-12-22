// Copyright (c) 2026 CyNRM Contributors
// SPDX-License-Identifier: MIT
//
// Mode 1: NeuralVolumetrics accelerated compute raymarcher.
// Single cynnlEvalInline call site inside the DDA Empty-Space Skipping loop for minimal
// SPIR-V size, low register pressure, and maximum GPU occupancy across NVIDIA & AMD.

import cynnl;
#if defined(CYNRM_PATH_COOPVEC)
import cynnl_inline_eval_coopvec;
#endif
import cynrm;

[[vk::binding(0, 0)]] StructuredBuffer<CynrmRaymarchParams> gParams;
[[vk::binding(1, 0)]] ByteAddressBuffer gOccGrid;
[[vk::binding(2, 0)]] StructuredBuffer<float> gSceneDepth;
[[vk::binding(3, 0)]] RWStructuredBuffer<float4> gOutRadTrans;
[[vk::binding(4, 0)]] RWStructuredBuffer<float4> gOutCompositedDepth;
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> gOutSteps;

// Specialization constants folded at VkPipeline creation so NVIDIA/AMD drivers dead-code-eliminate
// unused MLP width/output/input/layout variants and size register files strictly for the active preset!
[vk::constant_id(0)] const uint kCynrmSpecHiddenWidth = 0u;
[vk::constant_id(1)] const uint kCynrmSpecOutputDim = 0u;
[vk::constant_id(2)] const uint kCynrmSpecPaddedEncodedDim = 0u;
[vk::constant_id(3)] const uint kCynrmSpecCoopVecOptimal = 2u; // 0=rowMajor, 1=optimal, 2=runtime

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
    for (uint o = 0u; o < desc.outputDim; ++o) {
        outVec[o] = float(y[int(o)]);
    }
}
#endif

void evalVolumetricNetwork(CynrmRaymarchParams p, float3 u, float3 rayDir, out float4 outVals) {
    CynnlInlineEvalDesc desc = p.inlineDesc;
    if (kCynrmSpecHiddenWidth != 0u)      desc.hiddenWidth = kCynrmSpecHiddenWidth;
    if (kCynrmSpecOutputDim != 0u)        desc.outputDim = kCynrmSpecOutputDim;
    if (kCynrmSpecPaddedEncodedDim != 0u) desc.paddedEncodedDim = kCynrmSpecPaddedEncodedDim;
    if (kCynrmSpecCoopVecOptimal <= 1u)   desc.coopVecOptimalLayout = kCynrmSpecCoopVecOptimal;

    float inVec[CYNNL_MAX_HIDDEN];
    for (uint i = 0u; i < CYNNL_MAX_HIDDEN; ++i) {
        inVec[i] = 0.0;
    }
    inVec[0] = u.x;
    inVec[1] = u.y;
    inVec[2] = u.z;
    if (desc.inputDim >= 6u) {
        inVec[3] = rayDir.x;
        inVec[4] = rayDir.y;
        inVec[5] = rayDir.z;
    }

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

    outVals = float4(outVec[0], outVec[1], outVec[2], outVec[3]);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void mainVolumetric(uint3 tid : SV_DispatchThreadID) {
    CynrmRaymarchParams p = gParams[0];
    if (tid.x >= p.width || tid.y >= p.height) {
        return;
    }

    uint resScale = max(uint(p.bgHorizonScale.w + 0.5), 1u);
    float2 subOff = cynrmResolutionSubpixelOffset(resScale, p.frameIndex);
    float uvX = (float(tid.x) + subOff.x) / float(p.width);
    float uvY = (float(tid.y) + subOff.y) / float(p.height);

    CynrmRay ray = cynrmGenerateRay(p, uvX, uvY);

    float maxRayT = p.camForwardFar.w;
    if ((p.flags & CYNRM_FLAG_HAS_SCENE_DEPTH) != 0u) {
        uint fullX = min(uint(uvX * float(p.fullWidth)), p.fullWidth - 1u);
        uint fullY = min(uint(uvY * float(p.fullHeight)), p.fullHeight - 1u);
        maxRayT = min(maxRayT, gSceneDepth[fullY * p.fullWidth + fullX]);
    }

    float3 boxMin = p.aabbMinStyle.xyz;
    float3 boxMax = p.aabbMaxViewDep.xyz;
    float t0 = 0.0;
    float t1 = 0.0;

    float3 accumRad = float3(0.0);
    float transmittance = 1.0;
    float weightedT = 0.0;
    float weightSum = 0.0;
    uint steps = 0u;

    if (cynrmIntersectRayAabb(ray, boxMin, boxMax, p.camOriginNear.w, maxRayT, t0, t1)) {
        float diag = length(boxMax - boxMin);
        float stepSize = cynrmVolumetricStepSize(diag, t1 - t0, p.maxSteps, p.minStepSize, p.maxStepSize);
        int maxSamples = int(clamp(p.maxSteps, 1u, 1u << 30));
        float jitter = ((p.flags & CYNRM_FLAG_JITTER) != 0u)
            ? cynrmInterleavedGradientNoise(tid.xy, p.frameIndex)
            : 0.5;
        float tBase = t0 + jitter * stepSize;

        float cosTheta = dot(ray.dir, normalize(p.volSunDirPhaseG2.xyz));
        float phaseIsoRatio = 4.0 * CYNRM_PI * cynrmDualLobePhase(
            cosTheta, p.volAlbedoPhaseG1.w, p.volSunDirPhaseG2.w, p.volSunColorBlend.w);
        float phaseMod = (p.aabbMinStyle.w < 0.5)
            ? clamp(0.68 + 0.32 * phaseIsoRatio, 0.45, 1.85)
            : 1.0;

        float densityScale = p.volScaleParams.x;
        float radianceScale = p.volScaleParams.y;
        float emissionStrength = p.volScaleParams.z;
        float3 albedo = p.volAlbedoPhaseG1.xyz;
        float transThresh = p.surfParams.w;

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

        float tCurr = t0;
        int lastK = -1;
        uint maxOuterIter = useSkip ? (dims.x + dims.y + dims.z + 8u) : 1u;

        // Unified outer loop: 1 active span [t0, t1] when !useSkip, or DDA active cells when useSkip.
        // Contains a SINGLE cynnlEvalInline call site in the entire shader!
        for (uint iter = 0u; iter < maxOuterIter; ++iter) {
            float segStart = t0;
            float segEnd = t1;
            bool cellActive = true;

            if (useSkip) {
                if (any(cell < int3(0)) || any(cell >= int3(dims))) {
                    break;
                }
                float tNext = min(min(tMaxAxis.x, tMaxAxis.y), min(tMaxAxis.z, t1));
                segStart = max(tCurr, t0);
                segEnd = min(tNext, t1);
                cellActive = (segEnd > segStart) && (cynrmLoadOccRaw(gOccGrid, dims, uint3(cell)) > 0u);

                tCurr = tNext;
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
            }

            if (cellActive) {
                int kMin = int(ceil((segStart - tBase) / stepSize));
                bool terminated = false;
                for (int k = max(lastK + 1, kMin); k < maxSamples; ++k) {
                    float t = tBase + float(k) * stepSize;
                    if (t >= segEnd) {
                        break;
                    }
                    lastK = k;
                    float dt = min(stepSize, t1 - t);
                    float3 worldPos = ray.origin + ray.dir * t;
                    float3 u = cynrmWorldToNorm(worldPos, boxMin, boxMax);

                    float4 sampleOut;
                    evalVolumetricNetwork(p, u, ray.dir, sampleOut);
                    steps += 1u;

                    float sigma = max(0.0, sampleOut.x) * densityScale;
                    if (sigma > 1e-5) {
                        float stepTrans = exp(-sigma * dt);
                        float alpha = 1.0 - stepTrans;

                        float3 rad = max(float3(0.0), sampleOut.yzw) * radianceScale;
                        rad = rad * albedo * phaseMod;
                        if (emissionStrength > 0.0) {
                            rad += rad * (emissionStrength * dt);
                        }

                        float contrib = transmittance * alpha;
                        accumRad += rad * contrib;
                        weightedT += t * contrib;
                        weightSum += contrib;
                        transmittance *= stepTrans;

                        if (transmittance < transThresh) {
                            transmittance = 0.0;
                            terminated = true;
                            break;
                        }
                    }
                }
                if (terminated) {
                    break;
                }
            }

            if (useSkip && tCurr >= t1 - 1e-7) {
                break;
            }
        }
    }

    transmittance = clamp(transmittance, 0.0, 1.0);
    float3 bg = cynrmEvalSkyBackground(ray.dir, p);
    float3 composited = accumRad + bg * transmittance;
    float reprDepth = (weightSum > 1e-5) ? (weightedT / weightSum) : maxRayT;

    uint outIdx = tid.y * p.width + tid.x;
    gOutRadTrans[outIdx] = float4(accumRad, transmittance);
    gOutCompositedDepth[outIdx] = float4(composited, reprDepth);
    gOutSteps[outIdx] = steps;
}
