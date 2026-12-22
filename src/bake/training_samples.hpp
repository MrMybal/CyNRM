// Copyright (c) 2026 CyNRM Contributors
// SPDX-License-Identifier: MIT

// Training samples of the bakes (private to cynrm_bake, shared by the CPU and GPU bakers).

#pragma once

#include "cynnl/core/network.hpp"
#include "cynrm/core/procedural.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace cynrm::detail {

// Draws points of a volume with the values the network must learn there. `activeRatio` of the points are
// drawn near the matter (volume) or near the surface (SDF), the others anywhere in the box.
class TrainingSampler {
public:
    TrainingSampler(const DenseVolume3D& vol, uint32_t inputDim, uint32_t outputDim);

    // On the calling thread, from `rng`.
    void draw(uint32_t count, float activeRatio, cynnl::Rng& rng,
              std::vector<float>& inputs, std::vector<float>& targets) const;

    // In parallel. The samples depend on the arguments only, never on the number of threads.
    void drawParallel(uint32_t count, float activeRatio, uint64_t seed,
                      std::vector<float>& inputs, std::vector<float>& targets) const;

private:
    void drawRange(uint32_t begin, uint32_t end, float activeRatio, cynnl::Rng& rng,
                   std::vector<float>& inputs, std::vector<float>& targets) const;

    const DenseVolume3D& vol_;
    uint32_t inputDim_;
    uint32_t outputDim_;
    std::vector<uint32_t> active_; // packed voxels (x | (y << 10) | (z << 20))
};

// PSNR of the network, as it is used at run time (EMA weights, FP16), on these samples.
[[nodiscard]] double fieldPsnrDb(const cynnl::CpuNetwork& net, std::span<const float> inputs,
                                 std::span<const float> targets);

} // namespace cynrm::detail
