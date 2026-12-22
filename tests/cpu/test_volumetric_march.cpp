// Copyright (c) 2026 CyNRM Contributors
// SPDX-License-Identifier: MIT

#include "../common/test_assets.hpp"

#include "cynrm/core/raymarch_cpu.hpp"

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>

using namespace cynrm;

TEST_CASE("B1: maxSteps bounds the evaluations of a ray, whatever the size of the box") {
    constexpr uint32_t W = 16u, H = 16u;
    for (const float half : {0.01f, 1.0f, 10.0f, 100.0f, 1000.0f}) {
        CAPTURE(half);
        // Optical thickness 1 along an axis: nearly nothing stops the rays early.
        const DenseVolume3D v = test::constantVolume(test::cubeBox(half), 1.0f, {}, 0.5f / half);
        const auto occ = OccupancyMajorantGrid3D::buildFromDenseVolume(v, 16u);
        REQUIRE(occ.ok());
        const CameraParams cam = CameraParams::lookAt({1.1f * half, 0.7f * half, 3.0f * half}, {}, {0.0f, 1.0f, 0.0f},
                                                      40.0f, 1.0f, 0.05f * half, 100.0f * half);
        for (const uint32_t maxSteps : {1u, 8u, 24u}) {
            for (const bool skip : {false, true}) {
                for (const bool jitter : {false, true}) {
                    CAPTURE(maxSteps);
                    CAPTURE(skip);
                    CAPTURE(jitter);
                    RaymarchSettings s{};
                    s.maxSteps = maxSteps;
                    s.enableEmptySpaceSkipping = skip;
                    s.enableJitter = jitter;
                    const auto out = renderDenseVolumeCpu(v, &occ.value(), cam, W, H, s);
                    const uint32_t most = *std::max_element(out.stepCounts.begin(), out.stepCounts.end());
                    CHECK(most > 0u);
                    CHECK(most <= maxSteps);
                }
            }
        }
    }
}

TEST_CASE("B1: the same scene at another scale gives the same image") {
    constexpr uint32_t W = 24u, H = 24u;
    auto render = [&](float half) {
        const DenseVolume3D v = test::constantVolume(test::cubeBox(half), 1.0f, {0.5f, 0.6f, 0.7f}, 0.8f / half);
        const CameraParams cam = CameraParams::lookAt({1.1f * half, 0.7f * half, 3.0f * half}, {}, {0.0f, 1.0f, 0.0f},
                                                      40.0f, 1.0f, 0.05f * half, 100.0f * half);
        RaymarchSettings s{};
        s.enableJitter = false;
        return renderDenseVolumeCpu(v, nullptr, cam, W, H, s);
    };
    const auto metre = render(1.0f);
    for (const float half : {0.01f, 100.0f}) { // the object in other units
        CAPTURE(half);
        const auto other = render(half);
        CHECK(computeImageQuality(metre.compositedRgb, other.compositedRgb, W, H).psnrDb > 80.0);
        CHECK(other.avgStepsPerPixel == doctest::Approx(metre.avgStepsPerPixel).epsilon(0.02));
    }
}

TEST_CASE("B1: explicit step bounds stay within the budget and always end") {
    const DenseVolume3D v = test::constantVolume(test::cubeBox(1.0f), 1.0f, {}, 0.5f);
    const CameraParams cam = CameraParams::lookAt({0.0f, 0.0f, 3.0f}, {}, {0.0f, 1.0f, 0.0f}, 30.0f, 1.0f);
    RaymarchSettings s{};
    s.maxSteps = 24u;
    auto mostSteps = [&](float minStep, float maxStep) {
        s.minStepSize = minStep;
        s.maxStepSize = maxStep;
        const auto out = renderDenseVolumeCpu(v, nullptr, cam, 8u, 8u, s);
        return *std::max_element(out.stepCounts.begin(), out.stepCounts.end());
    };
    REQUIRE(mostSteps(1e-4f, 1e-3f) <= 24u); // finer than the budget allows
    CHECK(mostSteps(0.5f, 1.0f) <= 5u);      // a coarser step is honoured
    CHECK(mostSteps(0.0f, 0.1f) > 16u);      // so is a finer one within the budget
    CHECK(mostSteps(0.0f, 0.0f) <= 24u);     // used to loop for ever
}

TEST_CASE("B2: the samples of a ray cover its whole path through the volume") {
    const Aabb box = test::cubeBox(1.0f);
    const DenseVolume3D v = test::constantVolume(box, 1.0f, {0.5f, 0.5f, 0.5f}, 0.5f); // optical depth 1 across
    auto occ = OccupancyMajorantGrid3D::buildFromDenseVolume(v, 16u);
    REQUIRE(occ.ok());
    const CameraParams cam = CameraParams::lookAt({0.4f, 0.3f, 3.0f}, {}, {0.0f, 1.0f, 0.0f}, 40.0f, 1.0f);
    constexpr uint32_t W = 24u, H = 24u;
    for (const uint32_t maxSteps : {1u, 8u, 24u}) {
        for (const bool jitter : {false, true}) {
            for (const bool skip : {false, true}) {
                CAPTURE(maxSteps);
                CAPTURE(jitter);
                CAPTURE(skip);
                RaymarchSettings s{};
                s.maxSteps = maxSteps;
                s.enableJitter = jitter;
                s.enableEmptySpaceSkipping = skip;
                s.transmittanceThreshold = 0.0f;
                const auto f = renderDenseVolumeCpu(v, &occ.value(), cam, W, H, s);
                double worst = 0.0;
                for (uint32_t i = 0; i < W * H; ++i) {
                    const Ray ray = cam.generateRay((i % W + 0.5f) / W, (i / W + 0.5f) / H);
                    float t0 = 0.0f, t1 = 0.0f;
                    const bool in = intersectRayAabb(ray, box, cam.nearPlane, cam.farPlane, t0, t1);
                    const double expected = in ? std::exp(-0.5 * (t1 - t0)) : 1.0;
                    worst = std::max(worst, std::abs(f.radianceTransmittance[i].w - expected));
                }
                CHECK(worst < 1e-3);
            }
        }
    }
}
