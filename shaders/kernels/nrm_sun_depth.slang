// Copyright (c) 2026 CyNRM Contributors
// SPDX-License-Identifier: MIT
//
// Dynamic light of Mode 1: integral of the density from each node of the light grid to the edge of the
// box, towards the sun. Mirrors cynrm::buildSunDepth().

import cynnl;
import cynrm;

[[vk::binding(0, 0)]] StructuredBuffer<CynrmRaymarchParams> gParams;
[[vk::binding(1, 0)]] StructuredBuffer<float> gDensity;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> gOutSunDepth;

float distanceToEdge(float g, float rate) {
    float last = float(CYNRM_LIGHT_GRID_DIM - 1u);
    return rate > 0.0 ? (last - g) / rate : (rate < 0.0 ? -g / rate : 1e30);
}

[shader("compute")]
[numthreads(4, 4, 4)]
void mainSunDepth(uint3 tid : SV_DispatchThreadID) {
    float last = float(CYNRM_LIGHT_GRID_DIM - 1u);
    float3 ext = max(gParams[0].aabbMaxViewDep.xyz - gParams[0].aabbMinStyle.xyz, float3(1e-8));
    float3 rate = gParams[0].volSunDirPhaseG2.xyz * last / ext; // grid cells crossed per world unit
    float fastest = max(abs(rate.x), max(abs(rate.y), abs(rate.z)));

    float3 g = float3(tid);
    float exit = min(distanceToEdge(g.x, rate.x), min(distanceToEdge(g.y, rate.y), distanceToEdge(g.z, rate.z)));
    float steps = ceil(exit * fastest - 1e-3); // about one cell each
    float sum = 0.0;
    float stepLen = 0.0;
    if (steps >= 1.0) {
        stepLen = exit / steps;
        for (float s = 0.5; s < steps; s += 1.0) {
            sum += cynrmSampleLightGrid(gDensity, (g + rate * (s * stepLen)) / last);
        }
    }
    gOutSunDepth[(tid.z * CYNRM_LIGHT_GRID_DIM + tid.y) * CYNRM_LIGHT_GRID_DIM + tid.x] = sum * stepLen;
}
