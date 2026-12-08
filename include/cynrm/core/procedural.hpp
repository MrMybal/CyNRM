// Copyright (c) 2026 CyNRM Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynrm/core/types.hpp"

#include <cstdint>
#include <filesystem>
#include <vector>

namespace cynrm {

// Dense 3D voxel grid storing `channels` FP32 values per voxel in Z-Y-X order:
//   index(x, y, z, c) = (((z * dimY + y) * dimX + x) * channels + c)
// - Volumetric (4 channels): [density_norm, scatter_or_emit_r, scatter_or_emit_g, scatter_or_emit_b]
// - Surface    (1 channel) : [signed_distance_world]
struct DenseVolume3D {
    NrmMode mode = NrmMode::Volumetric;
    uint32_t dimX = 0;
    uint32_t dimY = 0;
    uint32_t dimZ = 0;
    uint32_t channels = 4;
    Aabb aabb{};
    VolumetricParams volumetric{};
    SurfaceParams surface{};
    std::vector<float> data;

    [[nodiscard]] bool valid() const noexcept {
        return dimX > 0 && dimY > 0 && dimZ > 0 && channels > 0 &&
               data.size() == static_cast<size_t>(dimX) * dimY * dimZ * channels;
    }

    [[nodiscard]] uint64_t voxelCount() const noexcept {
        return static_cast<uint64_t>(dimX) * dimY * dimZ;
    }

    [[nodiscard]] uint64_t denseFp16ByteSize() const noexcept {
        return voxelCount() * channels * 2ull;
    }

    [[nodiscard]] float at(uint32_t x, uint32_t y, uint32_t z, uint32_t c) const noexcept {
        return data[(static_cast<size_t>(z) * dimY + y) * dimX * channels + x * channels + c];
    }

    [[nodiscard]] float& at(uint32_t x, uint32_t y, uint32_t z, uint32_t c) noexcept {
        return data[(static_cast<size_t>(z) * dimY + y) * dimX * channels + x * channels + c];
    }

    // Trilinear sample at normalized coordinates u in [0, 1]^3.
    void sampleTrilinear(const Vec3& u, float* outChannels) const noexcept;
    [[nodiscard]] float sampleChannelTrilinear(const Vec3& u, uint32_t c) const noexcept;
};

// Procedural 3D generators (100% MIT clean-room, zero external OpenVDB dependency):
// 1. Realistic 3D Cumulus Cloud: Worley + Perlin FBM sculpted silhouette + multi-octave
//    pre-integrated multiple scattering light march baked into channels 1..3.
[[nodiscard]] DenseVolume3D generateCumulusCloud(uint32_t resolution = 64,
                                                 const Vec3& sunDir = {0.57735f, 0.65f, 0.494f},
                                                 uint32_t seed = 1337u);

// 2. Turbulent Smoke & Fire Plume: rising curl-warped density + blackbody thermal emission core.
[[nodiscard]] DenseVolume3D generateSmokeFirePlume(uint32_t resolution = 64,
                                                   uint32_t seed = 4242u);

// 3. Complex Organic Arch / Gyroid SDF (Mode 2): smooth-CSG organic arch carved by gyroid cavities.
[[nodiscard]] DenseVolume3D generateOrganicArchSdf(uint32_t resolution = 64,
                                                   uint32_t seed = 7777u);

// Analytical exact SDF evaluation of the Organic Arch (for exact ground-truth tests).
[[nodiscard]] float evalOrganicArchSdfAnalytical(const Vec3& worldPos) noexcept;

// Optional raw .bin 3D volume I/O (simple 32-byte header: magic "CYV3", dimX, dimY, dimZ, channels, mode, aabb).
[[nodiscard]] Status saveRawVolumeBin(const DenseVolume3D& vol, const std::filesystem::path& path);
[[nodiscard]] Result<DenseVolume3D> loadRawVolumeBin(const std::filesystem::path& path);

} // namespace cynrm
