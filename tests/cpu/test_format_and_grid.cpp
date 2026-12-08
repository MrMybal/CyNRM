// Copyright (c) 2026 CyNRM Contributors
// SPDX-License-Identifier: MIT

#include "cynrm/core/config.hpp"
#include "cynrm/core/format.hpp"
#include "cynrm/core/occupancy_grid.hpp"
#include "cynrm/core/procedural.hpp"

#include <doctest/doctest.h>

#include <cmath>
#include <filesystem>

using namespace cynrm;

TEST_CASE("OccupancyMajorantGrid3D volumetric zero false-negatives and DDA exactness") {
    const DenseVolume3D cloud = generateCumulusCloud(48u, {0.5f, 0.7f, 0.5f}, 123u);
    REQUIRE(cloud.valid());

    auto gridRes = OccupancyMajorantGrid3D::buildFromDenseVolume(cloud, 32u, 1e-4f);
    REQUIRE(gridRes.ok());
    const auto& grid = gridRes.value();
    CHECK(grid.valid());
    CHECK(grid.byteSize() == 32u * 32u * 32u); // 32 KiB (1 byte/voxel)
    CHECK(grid.emptyCellFraction() > 0.30f);
    CHECK(grid.emptyCellFraction() < 0.92f); // must contain non-trivial cloud mass!

    // Verify zero false-negatives at 5000 random points inside the AABB:
    // wherever trilinear density > 1e-4, the enclosing macro-cell MUST NOT be marked empty
    // and its majorant MUST be >= true density!
    cynnl::Rng rng(999ull);
    for (int i = 0; i < 5000; ++i) {
        const Vec3 u{rng.nextUniform01(), rng.nextUniform01(), rng.nextUniform01()};
        const float d = cloud.sampleChannelTrilinear(u, 0u);
        const uint32_t cx = std::min(static_cast<uint32_t>(u.x * grid.dimX()), grid.dimX() - 1u);
        const uint32_t cy = std::min(static_cast<uint32_t>(u.y * grid.dimY()), grid.dimY() - 1u);
        const uint32_t cz = std::min(static_cast<uint32_t>(u.z * grid.dimZ()), grid.dimZ() - 1u);

        if (d > 1e-4f) {
            CHECK_FALSE(grid.isCellSkippable(cx, cy, cz));
            CHECK(grid.cellValue(cx, cy, cz) + 1e-4f >= d);
        }
    }

    // Verify DDA traversal never skips any non-empty segment along 256 rays
    const CameraParams cam = CameraParams::lookAt({0.0f, 0.1f, 3.0f}, {0.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, 48.0f, 1.0f);
    uint64_t totalVisited = 0;
    uint64_t totalSkipped = 0;
    for (int py = 0; py < 16; ++py) {
        for (int px = 0; px < 16; ++px) {
            const Ray ray = cam.generateRay((px + 0.5f) / 16.0f, (py + 0.5f) / 16.0f);
            float t0 = 0.0f, t1 = 0.0f;
            if (!intersectRayAabb(ray, cloud.aabb, cam.nearPlane, cam.farPlane, t0, t1)) {
                continue;
            }

            std::vector<std::pair<float, float>> activeIntervals;
            const auto stats = grid.traverseDda(
                ray, cloud.aabb, t0, t1,
                [&](uint32_t, uint32_t, uint32_t, float cEnter, float cExit, float) -> bool {
                    activeIntervals.emplace_back(cEnter, cExit);
                    return true;
                });
            totalVisited += stats.cellsVisited;
            totalSkipped += stats.cellsSkipped;

            // Sample densely along [t0, t1]: any point with density > 1e-3 MUST fall inside an active interval!
            constexpr int kChecks = 64;
            for (int k = 0; k < kChecks; ++k) {
                const float t = t0 + (t1 - t0) * ((k + 0.5f) / static_cast<float>(kChecks));
                const Vec3 u = cloud.aabb.worldToNorm(ray.at(t));
                const float d = cloud.sampleChannelTrilinear(u, 0u);
                if (d > 1e-3f) {
                    bool covered = false;
                    for (const auto& [a, b] : activeIntervals) {
                        if (t >= a - 1e-4f && t <= b + 1e-4f) {
                            covered = true;
                            break;
                        }
                    }
                    REQUIRE(covered);
                }
            }
        }
    }
    CHECK(totalVisited > 0u);
    CHECK(totalSkipped > 0u);
}

TEST_CASE("OccupancyMajorantGrid3D surface SDF conservative lower bound (zero false negatives)") {
    const DenseVolume3D sdf = generateOrganicArchSdf(48u, 77u);
    auto gridRes = OccupancyMajorantGrid3D::buildFromSdfGrid(sdf, sdf.aabb, 32u, 0.0f);
    REQUIRE(gridRes.ok());
    const auto& grid = gridRes.value();
    CHECK(grid.mode() == NrmMode::Surface);
    CHECK(grid.emptyCellFraction() > 0.30f);

    cynnl::Rng rng(777ull);
    for (int i = 0; i < 4000; ++i) {
        const Vec3 u{rng.nextUniform01(), rng.nextUniform01(), rng.nextUniform01()};
        const float d = sdf.sampleChannelTrilinear(u, 0u);
        const uint32_t cx = std::min(static_cast<uint32_t>(u.x * grid.dimX()), grid.dimX() - 1u);
        const uint32_t cy = std::min(static_cast<uint32_t>(u.y * grid.dimY()), grid.dimY() - 1u);
        const uint32_t cz = std::min(static_cast<uint32_t>(u.z * grid.dimZ()), grid.dimZ() - 1u);

        if (grid.isCellSkippable(cx, cy, cz)) {
            // Skippable cell must be strictly outside surface (d > 0) and >= dequant(q)
            CHECK(d > 0.0f);
            CHECK(grid.cellValue(cx, cy, cz) <= d + 1e-3f);
        }
    }
}

TEST_CASE(".cynrm binary format serialization, CRC32 integrity, and corruption rejection") {
    const DenseVolume3D cloud = generateCumulusCloud(24u);
    auto occRes = OccupancyMajorantGrid3D::buildFromDenseVolume(cloud, 16u);
    REQUIRE(occRes.ok());

    auto netCfg = makeNetworkConfig(NrmMode::Volumetric, QualityPreset::Tiny2x16, false, 7u);
    auto netRes = cynnl::CpuNetwork::create(netCfg);
    REQUIRE(netRes.ok());

    NrmAsset asset;
    asset.mode = NrmMode::Volumetric;
    asset.preset = QualityPreset::Tiny2x16;
    asset.aabb = cloud.aabb;
    asset.volumetric = cloud.volumetric;
    asset.surface = cloud.surface;
    asset.sourceMeta = {cloud.dimX, cloud.dimY, cloud.dimZ, cloud.channels, cloud.denseFp16ByteSize()};
    asset.occupancyGrid = std::move(occRes.value());
    asset.network = std::make_shared<cynnl::CpuNetwork>(std::move(netRes.value()));

    auto bytesRes = serializeNrmAsset(asset, /*compactForInference=*/true);
    REQUIRE(bytesRes.ok());
    auto bytes = std::move(bytesRes.value());
    CHECK(bytes.size() > sizeof(CynrmFileHeader));

    // Clean round-trip
    auto loadedRes = deserializeNrmAsset(bytes);
    REQUIRE(loadedRes.ok());
    const auto& loaded = loadedRes.value();
    CHECK(loaded.mode == asset.mode);
    CHECK(loaded.preset == asset.preset);
    CHECK(loaded.occupancyGrid.dimX() == 16u);
    CHECK(loaded.occupancyGrid.emptyCellCount() == asset.occupancyGrid.emptyCellCount());
    CHECK(loaded.volumetric.densityScale == doctest::Approx(asset.volumetric.densityScale));

    // Corrupted payload byte -> ChecksumMismatch
    auto badPayload = bytes;
    badPayload[badPayload.size() / 2] ^= 0x5Au;
    auto badPayloadRes = deserializeNrmAsset(badPayload);
    CHECK_FALSE(badPayloadRes.ok());
    CHECK(badPayloadRes.status().code == StatusCode::ChecksumMismatch);

    // Corrupted header byte -> ChecksumMismatch
    auto badHeader = bytes;
    badHeader[12] ^= 0x01u;
    auto badHeaderRes = deserializeNrmAsset(badHeader);
    CHECK_FALSE(badHeaderRes.ok());
    CHECK(badHeaderRes.status().code == StatusCode::ChecksumMismatch);

    // Corrupted magic -> InvalidFormat
    auto badMagic = bytes;
    badMagic[0] = 'X';
    auto badMagicRes = deserializeNrmAsset(badMagic);
    CHECK_FALSE(badMagicRes.ok());
    CHECK(badMagicRes.status().code == StatusCode::InvalidFormat);

    // Atomic file save & load round-trip
    const auto tmpPath = std::filesystem::temp_directory_path() / "cynrm_test_roundtrip.cynrm";
    REQUIRE(saveNrmAsset(asset, tmpPath, true).ok());
    auto fileLoad = loadNrmAsset(tmpPath);
    REQUIRE(fileLoad.ok());
    CHECK(fileLoad.value().valid());
    std::error_code ec;
    std::filesystem::remove(tmpPath, ec);
}
