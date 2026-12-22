// Copyright (c) 2026 CyNRM Contributors
// SPDX-License-Identifier: MIT
//
// Light of a volume computed at render time (RaymarchSettings::dynamicLight): only the density of the
// volume is used. The sun is attenuated along its own path through the volume, which is read from a small
// grid: the density at the nodes (once per volume) gives the depth towards the sun (once per sun direction).

#pragma once

#include "cynrm/core/format.hpp"
#include "cynrm/core/procedural.hpp"
#include "cynrm/core/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace cynrm {

// Node (x, y, z) sits at (x, y, z) / (kLightGridDim - 1) in the box. Mirrored by CYNRM_LIGHT_GRID_DIM.
inline constexpr uint32_t kLightGridDim = 32;
using LightGrid = std::vector<float>; // kLightGridDim^3 values, x first

// Radiance scattered towards the viewer: multi-octave multiple scattering, Beer-Powder and an ambient term.
// `opticalDepth`: towards the sun. `density`: normalized (network output). `height`: 0 = bottom of the box,
// 1 = top. This is also the light baked by generateCumulusCloud(). Mirrored by cynrmScatteredLight().
[[nodiscard]] inline Vec3 scatteredLight(const VolumetricLight& light, float opticalDepth, float density,
                                         float height) noexcept {
    float ms = 0.0f;
    float a = 1.0f;
    float b = 1.0f;
    for (int oct = 0; oct < 4; ++oct) {
        ms += a * std::exp(-opticalDepth * b);
        a *= 0.52f;
        b *= 0.48f;
    }
    ms *= 0.58f; // normalize energy

    // Beer-Powder dark-edge silver lining modulation
    const float powder = 1.0f - light.powderStrength * std::exp(-opticalDepth * 2.2f);
    const float heightGrad = std::clamp((height * 2.0f - 1.0f + 0.55f) / 1.15f, 0.15f, 1.0f);
    return light.sunColor * (ms * powder)
         + light.ambientColor * (0.45f + 0.55f * heightGrad) * std::exp(-density * 0.65f);
}

// Normalized density at the nodes. The cells the occupancy grid of the asset declares empty count as empty,
// as they do when the volume is rendered.
[[nodiscard]] LightGrid buildLightDensity(const DenseVolume3D& vol);
[[nodiscard]] Result<LightGrid> buildLightDensity(const NrmAsset& asset);

// Integral of `density` from each node to the edge of the box towards `sunDir` (any length), in density x
// world units: multiply by densityScale to get an optical depth. Mirrored by nrm_sun_depth.slang.
[[nodiscard]] LightGrid buildSunDepth(const LightGrid& density, const Aabb& box, const Vec3& sunDir);

// Trilinear read at the normalized position `u`. Mirrored by cynrmSampleLightGrid().
[[nodiscard]] float sampleLightGrid(const LightGrid& grid, const Vec3& u) noexcept;

} // namespace cynrm
