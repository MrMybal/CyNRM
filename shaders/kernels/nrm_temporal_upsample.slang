// Copyright (c) 2026 CyNRM Contributors
// SPDX-License-Identifier: MIT
//
// Depth-Aware Bilateral Upsample + Temporal Reprojection + Early-Z Composite
// Reconstructs crisp full-resolution volumetrics from Half-Res (4x) or Quarter-Res (16x) traces.

import cynrm;

[[vk::binding(0, 0)]] StructuredBuffer<CynrmRaymarchParams> gParams;
[[vk::binding(1, 0)]] StructuredBuffer<float4> gLowResRadTrans;
[[vk::binding(2, 0)]] StructuredBuffer<float4> gLowResMeta;       // .w = effective volumetric depth
[[vk::binding(3, 0)]] StructuredBuffer<float> gSceneDepth;        // full-res scene depth (Early-Z)
[[vk::binding(4, 0)]] StructuredBuffer<float4> gHistoryRadTrans;  // previous frame full-res
[[vk::binding(5, 0)]] RWStructuredBuffer<float4> gOutRadTrans;    // current frame full-res (becomes next history)
[[vk::binding(6, 0)]] RWStructuredBuffer<float4> gOutComposited;  // final composited RGB + depth

float4 sampleHistoryBilinear(float2 uv, uint w, uint h) {
    float2 pos = uv * float2(float(w), float(h)) - float2(0.5);
    int2 p0 = int2(floor(pos));
    float2 f = frac(pos);
    int2 c00 = clamp(p0, int2(0), int2(int(w) - 1, int(h) - 1));
    int2 c10 = clamp(p0 + int2(1, 0), int2(0), int2(int(w) - 1, int(h) - 1));
    int2 c01 = clamp(p0 + int2(0, 1), int2(0), int2(int(w) - 1, int(h) - 1));
    int2 c11 = clamp(p0 + int2(1, 1), int2(0), int2(int(w) - 1, int(h) - 1));

    float4 v00 = gHistoryRadTrans[uint(c00.y) * w + uint(c00.x)];
    float4 v10 = gHistoryRadTrans[uint(c10.y) * w + uint(c10.x)];
    float4 v01 = gHistoryRadTrans[uint(c01.y) * w + uint(c01.x)];
    float4 v11 = gHistoryRadTrans[uint(c11.y) * w + uint(c11.x)];

    float4 top = lerp(v00, v10, f.x);
    float4 bot = lerp(v01, v11, f.x);
    return lerp(top, bot, f.y);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void mainTemporalUpsample(uint3 tid : SV_DispatchThreadID) {
    CynrmRaymarchParams p = gParams[0];
    if (tid.x >= p.fullWidth || tid.y >= p.fullHeight) {
        return;
    }

    float uvX = (float(tid.x) + 0.5) / float(p.fullWidth);
    float uvY = (float(tid.y) + 0.5) / float(p.fullHeight);
    uint fullIdx = tid.y * p.fullWidth + tid.x;

    bool hasDepth = (p.flags & CYNRM_FLAG_HAS_SCENE_DEPTH) != 0u;
    float centerSceneDepth = hasDepth ? gSceneDepth[fullIdx] : p.camForwardFar.w;

    // 1. Depth-Aware Bilateral Upsample over 3x3 low-res neighborhood
    float2 lowCoord = float2(uvX * float(p.width), uvY * float(p.height)) - float2(0.5);
    int2 baseLow = int2(round(lowCoord));

    float4 sumRT = float4(0.0);
    float sumDepth = 0.0;
    float sumW = 0.0;
    float4 minRT = float4(1e20);
    float4 maxRT = float4(-1e20);

    float invSigma = 1.0 / max(p.bilateralDepthSigma, 1e-4);
    uint resScale = max(uint(p.bgHorizonScale.w + 0.5), 1u);
    float2 subOff = cynrmResolutionSubpixelOffset(resScale, p.frameIndex);

    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int2 lc = clamp(baseLow + int2(dx, dy), int2(0), int2(int(p.width) - 1, int(p.height) - 1));
            uint lowIdx = uint(lc.y) * p.width + uint(lc.x);
            float4 rt = gLowResRadTrans[lowIdx];
            float volDepth = gLowResMeta[lowIdx].w;

            // Spatial Gaussian weight in low-res pixel space
            float2 lowCenter = float2(float(lc.x), float(lc.y)) + subOff - float2(0.5);
            float2 diff = lowCoord - lowCenter;
            float wSpatial = exp(-0.85 * dot(diff, diff));

            // Depth-aware bilateral weight against full-res opaque scene geometry
            float wDepth = 1.0;
            if (hasDepth) {
                uint sampleFullX = min(uint((float(lc.x) + subOff.x) / float(p.width) * float(p.fullWidth)), p.fullWidth - 1u);
                uint sampleFullY = min(uint((float(lc.y) + subOff.y) / float(p.height) * float(p.fullHeight)), p.fullHeight - 1u);
                float lowSceneDepth = gSceneDepth[sampleFullY * p.fullWidth + sampleFullX];
                float dDiff = abs(centerSceneDepth - lowSceneDepth);
                wDepth = exp(-dDiff * invSigma);
            }

            float w = wSpatial * wDepth;
            sumRT += rt * w;
            sumDepth += volDepth * w;
            sumW += w;

            // Track neighborhood AABB for temporal variance/min-max clamping
            if (wDepth > 0.25) {
                minRT = min(minRT, rt);
                maxRT = max(maxRT, rt);
            }
        }
    }

    float4 currentRT;
    float reprDepth;
    if (sumW > 1e-6) {
        currentRT = sumRT / sumW;
        reprDepth = sumDepth / sumW;
    } else {
        int2 lc = clamp(baseLow, int2(0), int2(int(p.width) - 1, int(p.height) - 1));
        uint lowIdx = uint(lc.y) * p.width + uint(lc.x);
        currentRT = gLowResRadTrans[lowIdx];
        reprDepth = gLowResMeta[lowIdx].w;
    }

    if (minRT.x > maxRT.x) {
        minRT = currentRT;
        maxRT = currentRT;
    }

    // 2. Temporal Reprojection with prevViewProj + neighborhood clamping
    CynrmRay ray = cynrmGenerateRay(p, uvX, uvY);
    float4 finalRT = currentRT;
    if ((p.flags & CYNRM_FLAG_HAS_HISTORY) != 0u && p.frameIndex > 0u) {
        float3 worldPos = ray.origin + ray.dir * min(reprDepth, centerSceneDepth);
        float4 prevClip = cynrmMulPrevViewProj(p, float4(worldPos, 1.0));
        if (prevClip.w > 1e-5) {
            float2 prevNdc = prevClip.xy / prevClip.w;
            float2 prevUv = float2(prevNdc.x * 0.5 + 0.5, 0.5 - prevNdc.y * 0.5);
            if (prevUv.x >= 0.0 && prevUv.x <= 1.0 && prevUv.y >= 0.0 && prevUv.y <= 1.0) {
                float4 hist = sampleHistoryBilinear(prevUv, p.fullWidth, p.fullHeight);
                // Softly expand clamp box slightly to suppress high-frequency jitter while rejecting ghosts
                float4 margin = max((maxRT - minRT) * 0.12, float4(0.015));
                float4 clampedHist = clamp(hist, max(minRT - margin, float4(0.0)), min(maxRT + margin, float4(100.0, 100.0, 100.0, 1.0)));
                finalRT = lerp(clampedHist, currentRT, clamp(p.temporalAlpha, 0.02, 1.0));
            }
        }
    }

    finalRT.rgb = max(finalRT.rgb, float3(0.0));
    finalRT.a = clamp(finalRT.a, 0.0, 1.0);

    float3 bg = cynrmEvalSkyBackground(ray.dir, p);
    float3 composited = finalRT.rgb + bg * finalRT.a;

    gOutRadTrans[fullIdx] = finalRT;
    gOutComposited[fullIdx] = float4(composited, reprDepth);
}
