// Copyright (c) 2026 CyNRM Contributors
// SPDX-License-Identifier: MIT

#include "../../src/bake/training_samples.hpp"
#include "../common/test_assets.hpp"

#include "cynnl/core/thread_pool.hpp"

#include <algorithm>
#include <array>

using namespace cynrm;

namespace {

struct Pool {
    std::vector<float> inputs, targets;
};

Pool drawWith(uint32_t threads, const detail::TrainingSampler& sampler, uint32_t count, uint64_t seed) {
    cynnl::setThreadCount(threads);
    Pool p;
    sampler.drawParallel(count, 0.85f, seed, p.inputs, p.targets);
    cynnl::setThreadCount(0u);
    return p;
}

size_t distinctPoints(const std::vector<float>& inputs) {
    std::vector<std::array<float, 3>> points(inputs.size() / 3u);
    for (size_t i = 0; i < points.size(); ++i) {
        points[i] = {inputs[3u * i], inputs[3u * i + 1u], inputs[3u * i + 2u]};
    }
    std::sort(points.begin(), points.end());
    return static_cast<size_t>(std::unique(points.begin(), points.end()) - points.begin());
}

} // namespace

TEST_CASE("B9: the training samples do not depend on the number of threads") {
    const DenseVolume3D cloud = generateCumulusCloud(24u);
    const DenseVolume3D arch = generateOrganicArchSdf(24u);
    constexpr uint32_t kCount = 16u * 4096u; // pool of the GPU bake
    for (const DenseVolume3D* vol : {&cloud, &arch}) {
        const detail::TrainingSampler sampler(*vol, 3u, vol->mode == NrmMode::Volumetric ? 4u : 1u);
        for (const uint64_t seed : {uint64_t{0}, uint64_t{42}}) {
            CAPTURE(seed);
            const Pool one = drawWith(1u, sampler, kCount, seed);
            for (const uint32_t threads : {3u, 8u, 32u}) {
                CAPTURE(threads);
                const Pool many = drawWith(threads, sampler, kCount, seed);
                CHECK(many.inputs == one.inputs);
                CHECK(many.targets == one.targets);
                // No block repeats the numbers of another one.
                CHECK(distinctPoints(many.inputs) > kCount - kCount / 1000u);
            }
            CHECK(drawWith(8u, sampler, kCount, seed + 1u).inputs != one.inputs);
        }
        // The last block may be short.
        const Pool odd = drawWith(8u, sampler, 1000u, 42u);
        CHECK(odd.inputs == drawWith(1u, sampler, 1000u, 42u).inputs);
        CHECK(odd.inputs.size() == 3000u);
    }
}
