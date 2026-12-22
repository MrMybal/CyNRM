// Copyright (c) 2026 CyNRM Contributors
// SPDX-License-Identifier: MIT

#include "cynrm/core/occupancy_grid.hpp"
#include "cynrm/core/procedural.hpp"

#include "cynnl/core/network.hpp" // Rng

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

using namespace cynrm;

namespace {

OccupancyMajorantGrid3D gridOf(uint32_t dx, uint32_t dy, uint32_t dz, NrmMode mode, const std::vector<uint8_t>& cells) {
    OccupancyGridHeader h{};
    h.dimX = dx;
    h.dimY = dy;
    h.dimZ = dz;
    h.mode = static_cast<uint32_t>(mode);
    auto res = OccupancyMajorantGrid3D::fromRaw(h, cells);
    REQUIRE(res.ok());
    return std::move(res.value());
}

// Mostly empty volumetric grid: `active` random cells.
OccupancyMajorantGrid3D sparseGrid(uint32_t dim, uint32_t active, uint64_t seed) {
    std::vector<uint8_t> cells(static_cast<size_t>(dim) * dim * dim, 0u);
    cynnl::Rng rng(seed);
    for (uint32_t i = 0; i < active; ++i) {
        cells[rng.nextU32() % cells.size()] = 200u;
    }
    return gridOf(dim, dim, dim, NrmMode::Volumetric, cells);
}

Ray randomRay(cynnl::Rng& rng, const Aabb& box) {
    const Vec3 c = box.center();
    const Vec3 e = box.extent();
    const Vec3 from{c.x + e.x * rng.nextUniform(-1.5f, 1.5f), c.y + e.y * rng.nextUniform(-1.5f, 1.5f),
                    c.z + e.z * rng.nextUniform(-1.5f, 1.5f)};
    const Vec3 to = box.normToWorld({rng.nextUniform01(), rng.nextUniform01(), rng.nextUniform01()});
    return {from, normalize(to - from)};
}

} // namespace

TEST_CASE("O1: the skip distance of a cell is its distance to the nearest active cell") {
    cynnl::Rng rng(5u);
    for (const NrmMode mode : {NrmMode::Volumetric, NrmMode::Surface}) {
        const uint32_t dx = 9u, dy = 14u, dz = 11u;
        // Volumetric: 0 = empty. Surface: 0 = may hold the surface.
        std::vector<uint8_t> cells(static_cast<size_t>(dx) * dy * dz, mode == NrmMode::Volumetric ? 0u : 9u);
        for (int i = 0; i < 4; ++i) {
            cells[rng.nextU32() % cells.size()] = mode == NrmMode::Volumetric ? 9u : 0u;
        }
        const auto grid = gridOf(dx, dy, dz, mode, cells);
        for (int z = 0; z < static_cast<int>(dz); ++z) {
            for (int y = 0; y < static_cast<int>(dy); ++y) {
                for (int x = 0; x < static_cast<int>(dx); ++x) {
                    int expected = 255;
                    for (int c = 0; c < static_cast<int>(cells.size()); ++c) {
                        const int ax = c % 9, ay = (c / 9) % 14, az = c / (9 * 14);
                        if (!grid.isCellSkippable(ax, ay, az)) {
                            expected = std::min(expected, std::max({std::abs(ax - x), std::abs(ay - y), std::abs(az - z)}));
                        }
                    }
                    REQUIRE(grid.skipDistance(x, y, z) == expected);
                }
            }
        }
    }
    // Nothing to march through: one step leaves the grid.
    CHECK(gridOf(5u, 5u, 5u, NrmMode::Volumetric, std::vector<uint8_t>(125u, 0u)).skipDistance(2u, 2u, 2u) == 255u);
}

TEST_CASE("O1: long skips miss no active cell and give the intervals of the exact traversal") {
    cynnl::Rng rng(11u);
    const Aabb box{{-1.0f, -2.0f, 0.5f}, {3.0f, 1.0f, 2.0f}}; // cells are not cubes
    for (const uint32_t active : {0u, 3u, 40u, 2000u}) {
        CAPTURE(active);
        const auto grid = sparseGrid(32u, active, 100u + active);
        const Vec3 cell{box.extent().x / 32.0f, box.extent().y / 32.0f, box.extent().z / 32.0f};
        for (int r = 0; r < 400; ++r) {
            Ray ray = randomRay(rng, box);
            if (r % 8 == 0) { // rays along an axis
                ray.dir = {r % 3 == 0 ? 1.0f : 0.0f, r % 3 == 1 ? -1.0f : 0.0f, r % 3 == 2 ? 1.0f : 0.0f};
            }
            float t0 = 0.0f, t1 = 0.0f;
            if (!intersectRayAabb(ray, box, 0.0f, 1e6f, t0, t1)) {
                continue;
            }
            std::vector<std::array<float, 2>> seen;
            float last = t0;
            bool ordered = true;
            (void)grid.traverseDda(ray, box, t0, t1, [&](uint32_t cx, uint32_t cy, uint32_t cz, float a, float b, float) {
                ordered = ordered && a >= last && b > a && !grid.isCellSkippable(cx, cy, cz);
                last = b;
                seen.push_back({a, b});
                return true;
            });
            CHECK(ordered);
            // Reference: slab test against every active cell.
            double expected = 0.0;
            for (uint32_t z = 0; z < 32u; ++z) {
                for (uint32_t y = 0; y < 32u; ++y) {
                    for (uint32_t x = 0; x < 32u; ++x) {
                        if (grid.isCellSkippable(x, y, z)) {
                            continue;
                        }
                        const Vec3 lo{box.minBounds.x + x * cell.x, box.minBounds.y + y * cell.y, box.minBounds.z + z * cell.z};
                        float a = 0.0f, b = 0.0f;
                        if (!intersectRayAabb(ray, {lo, lo + cell}, t0, t1, a, b) || b - a < 1e-3f) {
                            continue;
                        }
                        expected += b - a;
                        const float mid = 0.5f * (a + b);
                        REQUIRE(std::any_of(seen.begin(), seen.end(), [&](const auto& s) { return s[0] <= mid && mid <= s[1]; }));
                    }
                }
            }
            double total = 0.0;
            for (const auto& s : seen) {
                total += s[1] - s[0];
            }
            CHECK(total == doctest::Approx(expected).epsilon(0.01).scale(1.0));
        }
    }
}

TEST_CASE("O1: a hollow volume is crossed in a few grid reads") {
    const Aabb box{};
    for (const uint32_t dim : {32u, 64u}) {
        CAPTURE(dim);
        const auto grid = sparseGrid(dim, 3u, 7u);
        const CameraParams cam = CameraParams::lookAt({1.2f, 0.9f, 2.6f}, {}, {0.0f, 1.0f, 0.0f}, 45.0f, 1.0f);
        uint64_t crossed = 0u, read = 0u, rays = 0u;
        for (int py = 0; py < 32; ++py) {
            for (int px = 0; px < 32; ++px) {
                const Ray ray = cam.generateRay((px + 0.5f) / 32.0f, (py + 0.5f) / 32.0f);
                float t0 = 0.0f, t1 = 0.0f;
                if (!intersectRayAabb(ray, box, cam.nearPlane, cam.farPlane, t0, t1)) {
                    continue;
                }
                const auto st = grid.traverseDda(ray, box, t0, t1, [](auto...) { return true; });
                crossed += st.cellsVisited;
                read += st.gridReads;
                ++rays;
            }
        }
        MESSAGE("grid " << dim << "^3: " << static_cast<double>(crossed) / rays << " cells crossed, "
                        << static_cast<double>(read) / rays << " read per ray");
        CHECK(crossed > rays * dim / 2u);
        CHECK(read * 4u < crossed);
    }
}
