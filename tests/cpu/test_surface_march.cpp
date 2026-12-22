// Copyright (c) 2026 CyNRM Contributors
// SPDX-License-Identifier: MIT

#include "../common/test_assets.hpp"

#include "cynrm/core/raymarch_cpu.hpp"

#include <algorithm>
#include <cmath>
#include <string>

using namespace cynrm;

namespace {

// Rays that only graze a surface may be hits or misses: they come within hitEpsilon without entering it.
bool entersSurface(const DenseVolume3D& sdf, const CameraParams& cam, const Ray& ray) {
    float t0 = 0.0f, t1 = 0.0f;
    if (!intersectRayAabb(ray, sdf.aabb, cam.nearPlane, cam.farPlane, t0, t1)) {
        return false;
    }
    for (float t = t0; t < t1; t += 5e-4f) {
        if (sdf.sampleChannelTrilinear(sdf.aabb.worldToNorm(ray.at(t)), 0u) < 0.0f) {
            return true;
        }
    }
    return false;
}

} // namespace

TEST_CASE("B3: over-relaxed steps do not go through a surface at the end of a segment") {
    constexpr uint32_t N = 256u;
    const DenseVolume3D bars = test::thinBars(128u);
    const DenseVolume3D arch = generateOrganicArchSdf(64u, 7777u);
    const CameraParams front = CameraParams::lookAt({0.4f, 0.5f, 3.0f}, {}, {0.0f, 1.0f, 0.0f}, 50.0f, 1.0f);
    const CameraParams above = CameraParams::lookAt({0.4f, 2.6f, 1.6f}, {}, {0.0f, 1.0f, 0.0f}, 50.0f, 1.0f);
    struct Scene {
        const char* name;
        const DenseVolume3D& sdf;
        const CameraParams& cam;
    };
    for (const Scene& scene : {Scene{"bars", bars, front}, Scene{"arch, front", arch, front}, Scene{"arch, above", arch, above}}) {
        auto occ = OccupancyMajorantGrid3D::buildFromSdfGrid(scene.sdf, scene.sdf.aabb, 32u);
        REQUIRE(occ.ok());
        const auto render = [&](bool relax, bool skip) {
            RaymarchSettings s{};
            s.enableOverRelaxation = relax;
            s.enableEmptySpaceSkipping = skip;
            return renderDenseSdfCpu(scene.sdf, &occ.value(), scene.cam, N, N, s);
        };
        const auto reference = render(false, false);
        for (const bool skip : {false, true}) {
            const auto plain = render(false, skip);
            const auto relaxed = render(true, skip);
            uint32_t missed = 0u;
            for (uint32_t i = 0; i < N * N; ++i) {
                if (reference.hitMask[i] != 0u && relaxed.hitMask[i] == 0u) {
                    const Ray ray = scene.cam.generateRay((static_cast<float>(i % N) + 0.5f) / N,
                                                          (static_cast<float>(i / N) + 0.5f) / N);
                    missed += entersSurface(scene.sdf, scene.cam, ray) ? 1u : 0u;
                }
            }
            MESSAGE(std::string(scene.name) << std::string(skip ? ", skip: " : ", no skip: ") << missed << " of " << reference.totalHits
                               << " hits missed, " << relaxed.avgStepsPerPixel << " steps per pixel (plain "
                               << plain.avgStepsPerPixel << ")");
            CHECK(missed == 0u);
        }
    }
}
