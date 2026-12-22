// Copyright (c) 2026 CyNRM Contributors
// SPDX-License-Identifier: MIT

#include "../common/test_assets.hpp"
#include "test_host.hpp"

#include "cynrm/core/raymarch_cpu.hpp"

#include <algorithm>
#include <cmath>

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
