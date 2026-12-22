// Copyright (c) 2026 CyNRM Contributors
// SPDX-License-Identifier: MIT

#include "../common/test_assets.hpp"
#include "test_host.hpp"

#include "cynrm/bake/baker.hpp"
#include "cynrm/core/raymarch_cpu.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

using namespace cynrm;
using namespace cynrm::vk;

TEST_CASE("B1 (GPU): maxSteps bounds the evaluations of a ray, whatever the size of the box") {
    auto& host = test::sharedHost();
    constexpr uint32_t W = 32u, H = 32u;
    for (const float half : {1.0f, 1000.0f}) {
        CAPTURE(half);
        const NrmAsset asset = test::constantAsset(test::cubeBox(half), 1.0f, {0.5f, 0.6f, 0.7f}, 0.5f / half);
        const CameraParams cam = CameraParams::lookAt({1.1f * half, 0.7f * half, 3.0f * half}, {}, {0.0f, 1.0f, 0.0f},
                                                      40.0f, 1.0f, 0.05f * half, 100.0f * half);
        auto sess = test::makeSession(asset, W, H);
        auto cpu = CpuNrmSession::create(asset);
        REQUIRE(cpu.ok());
        for (const uint32_t maxSteps : {8u, 24u}) {
            for (const bool skip : {false, true}) {
                CAPTURE(maxSteps);
                CAPTURE(skip);
                RaymarchSettings s{};
                s.maxSteps = maxSteps;
                s.enableEmptySpaceSkipping = skip;
                s.enableJitter = false;
                auto gpu = sess.renderVolumetricSync(host.queue(), host.commandPool(), cam, W, H, s);
                REQUIRE(gpu.ok());
                const auto& steps = gpu.value().stepCounts;
                CHECK(*std::max_element(steps.begin(), steps.end()) > 0u);
                CHECK(*std::max_element(steps.begin(), steps.end()) <= maxSteps);
                const auto ref = cpu.value().renderVolumetric(cam, W, H, s);
                CHECK(computeImageQuality(ref.compositedRgb, gpu.value().compositedRgb, W, H).psnrDb > 60.0);
            }
        }
    }
}

TEST_CASE("O1 (GPU): long skips through a hollow volume march the same cells as the CPU") {
    auto& host = test::sharedHost();
    constexpr uint32_t W = 96u, H = 96u;
    // The network is dense everywhere: a missed or an extra cell changes the image and the step counts.
    NrmAsset asset = test::constantAsset({{-1.0f, -0.5f, -2.0f}, {1.0f, 1.0f, 1.0f}}, 1.0f, {0.5f, 0.6f, 0.7f}, 1.5f);
    OccupancyGridHeader h{};
    h.dimX = h.dimY = h.dimZ = 32u;
    std::vector<uint8_t> cells(32u * 32u * 32u, 0u);
    cynnl::Rng rng(3u);
    for (int i = 0; i < 600; ++i) {
        cells[rng.nextU32() % cells.size()] = 255u;
    }
    auto grid = OccupancyMajorantGrid3D::fromRaw(h, cells);
    REQUIRE(grid.ok());
    asset.occupancyGrid = std::move(grid.value());

    const CameraParams cam = CameraParams::lookAt({1.4f, 0.9f, 3.0f}, {0.0f, 0.2f, -0.5f}, {0.0f, 1.0f, 0.0f}, 45.0f, 1.0f);
    RaymarchSettings s{};
    s.maxSteps = 96u;
    s.enableJitter = false;
    auto sess = test::makeSession(asset, W, H);
    auto cpu = CpuNrmSession::create(asset);
    REQUIRE(cpu.ok());
    auto gpu = sess.renderVolumetricSync(host.queue(), host.commandPool(), cam, W, H, s);
    REQUIRE(gpu.ok());
    const auto ref = cpu.value().renderVolumetric(cam, W, H, s);
    size_t marched = 0u, different = 0u;
    for (size_t i = 0; i < ref.stepCounts.size(); ++i) {
        marched += ref.stepCounts[i] > 0u ? 1u : 0u;
        different += ref.stepCounts[i] != gpu.value().stepCounts[i] ? 1u : 0u;
    }
    CHECK(marched > 1000u);
    CHECK(different * 500u < ref.stepCounts.size()); // samples that fall on a cell boundary
    CHECK(computeImageQuality(ref.compositedRgb, gpu.value().compositedRgb, W, H).psnrDb > 45.0);
}

TEST_CASE("A1 (GPU): the light may change every frame and matches the CPU") {
    auto& host = test::sharedHost();
    constexpr uint32_t W = 96u, H = 96u;
    // Constant density cut into a hollow shape by the occupancy grid.
    NrmAsset asset = test::constantAsset({{-1.0f, -0.5f, -1.0f}, {1.0f, 1.0f, 1.5f}}, 1.0f, {0.5f, 0.6f, 0.7f}, 3.0f);
    OccupancyGridHeader h{};
    h.dimX = h.dimY = h.dimZ = 16u;
    std::vector<uint8_t> cells(16u * 16u * 16u, 0u);
    for (uint32_t i = 0; i < cells.size(); ++i) {
        const uint32_t x = i % 16u, y = (i / 16u) % 16u, z = i / 256u;
        cells[i] = (x + z < 14u || y > 11u) ? 255u : 0u;
    }
    auto grid = OccupancyMajorantGrid3D::fromRaw(h, cells);
    REQUIRE(grid.ok());
    asset.occupancyGrid = std::move(grid.value());

    const CameraParams cam = CameraParams::lookAt({1.4f, 0.9f, 3.4f}, {0.0f, 0.2f, 0.0f}, {0.0f, 1.0f, 0.0f}, 45.0f, 1.0f);
    RaymarchSettings s{};
    s.enableJitter = false;

    auto baked = test::makeSession(asset, W, H);
    s.dynamicLight = bakedLight(asset.volumetric);
    CHECK_FALSE(baked.renderVolumetricSync(host.queue(), host.commandPool(), cam, W, H, s).ok());

    auto sess = test::makeSession(asset, W, H, cynnl::ExecutionBackend::Auto, /*dynamicLighting=*/true);
    auto cpu = CpuNrmSession::create(asset);
    REQUIRE(cpu.ok());
    std::vector<Vec3> previous;
    // The last one has no direction: straight up, as normalize() decides on the CPU.
    for (const Vec3& sun : {Vec3{0.5f, 0.6f, 0.4f}, Vec3{-1.0f, 0.1f, 0.0f}, Vec3{0.0f, -2.0f, 0.0f}, Vec3{}}) {
        CAPTURE(sun.x);
        CAPTURE(sun.y);
        s.dynamicLight->sunDir = sun;
        s.dynamicLight->sunColor = {2.0f, 1.0f + sun.y, 0.5f};
        auto gpu = sess.renderVolumetricSync(host.queue(), host.commandPool(), cam, W, H, s);
        REQUIRE(gpu.ok());
        const auto ref = cpu.value().renderVolumetric(cam, W, H, s);
        CHECK(computeImageQuality(ref.compositedRgb, gpu.value().compositedRgb, W, H).psnrDb > 45.0);
        if (!previous.empty()) {
            CHECK(computeImageQuality(previous, gpu.value().compositedRgb, W, H).psnrDb < 35.0);
        }
        previous = gpu.value().compositedRgb;
    }
    // Back to the baked light in the same session.
    s.dynamicLight.reset();
    auto a = sess.renderVolumetricSync(host.queue(), host.commandPool(), cam, W, H, s);
    auto b = baked.renderVolumetricSync(host.queue(), host.commandPool(), cam, W, H, s);
    REQUIRE((a.ok() && b.ok()));
    CHECK(computeImageQuality(a.value().compositedRgb, b.value().compositedRgb, W, H).psnrDb > 90.0);
}

TEST_CASE("B2 (GPU): the samples of a ray cover its whole path through the volume") {
    auto& host = test::sharedHost();
    constexpr uint32_t W = 32u, H = 32u;
    const Aabb box = test::cubeBox(1.0f);
    const NrmAsset asset = test::constantAsset(box, 1.0f, {0.5f, 0.5f, 0.5f}, 0.5f); // optical depth 1 across
    const CameraParams cam = CameraParams::lookAt({0.4f, 0.3f, 3.0f}, {}, {0.0f, 1.0f, 0.0f}, 40.0f, 1.0f);
    auto sess = test::makeSession(asset, W, H);
    for (const uint32_t maxSteps : {8u, 24u}) {
        for (const bool jitter : {false, true}) {
            for (const bool skip : {false, true}) {
                CAPTURE(maxSteps);
                CAPTURE(jitter);
                CAPTURE(skip);
                RaymarchSettings s{};
                s.maxSteps = maxSteps;
                s.enableJitter = jitter;
                s.enableEmptySpaceSkipping = skip;
                auto f = sess.renderVolumetricSync(host.queue(), host.commandPool(), cam, W, H, s);
                REQUIRE(f.ok());
                double worst = 0.0;
                for (uint32_t i = 0; i < W * H; ++i) {
                    const Ray ray = cam.generateRay((i % W + 0.5f) / W, (i / W + 0.5f) / H);
                    float t0 = 0.0f, t1 = 0.0f;
                    const bool in = intersectRayAabb(ray, box, cam.nearPlane, cam.farPlane, t0, t1);
                    const double expected = in ? std::exp(-0.5 * (t1 - t0)) : 1.0;
                    worst = std::max(worst, std::abs(f.value().radianceTransmittance[i].w - expected));
                }
                CHECK(worst < 3e-3); // half precision
            }
        }
    }
}

TEST_CASE("B3 (GPU): over-relaxed steps do not go through a surface at the end of a segment") {
    auto& host = test::sharedHost();
    constexpr uint32_t N = 256u;
    BakeOptions opts{};
    opts.backend = BakeBackend::Gpu;
    opts.trainSteps = 500u;
    opts.batchSize = 8192u;
    opts.vkDeviceFilter = host.ctx().capabilities().deviceName;
    auto bake = bakeVolumeGpu(test::thinBars(64u), opts);
    REQUIRE(bake.ok());
    const CameraParams cam = CameraParams::lookAt({0.4f, 0.5f, 3.0f}, {}, {0.0f, 1.0f, 0.0f}, 50.0f, 1.0f);
    auto sess = test::makeSession(bake.value().asset, N, N);
    for (const bool skip : {false, true}) {
        CAPTURE(skip);
        RaymarchSettings s{};
        s.enableEmptySpaceSkipping = skip;
        s.enableOverRelaxation = false;
        auto plain = sess.renderSurfaceSync(host.queue(), host.commandPool(), cam, N, N, s);
        s.enableOverRelaxation = true;
        auto relaxed = sess.renderSurfaceSync(host.queue(), host.commandPool(), cam, N, N, s);
        REQUIRE((plain.ok() && relaxed.ok()));
        uint32_t missed = 0u;
        for (size_t i = 0; i < plain.value().hitMask.size(); ++i) {
            missed += (plain.value().hitMask[i] != 0u && relaxed.value().hitMask[i] == 0u) ? 1u : 0u;
        }
        MESSAGE(missed << " of " << plain.value().totalHits << " hits missed, "
                       << relaxed.value().avgStepsPerPixel << " steps per pixel");
        CHECK(plain.value().totalHits > 10000u);
        CHECK(missed * 500u < plain.value().totalHits); // grazing rays
    }
}
