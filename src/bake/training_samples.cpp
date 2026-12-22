// Copyright (c) 2026 CyNRM Contributors
// SPDX-License-Identifier: MIT

#include "training_samples.hpp"

#include "cynnl/core/thread_pool.hpp"

#include <algorithm>
#include <cmath>

namespace cynrm::detail {

TrainingSampler::TrainingSampler(const DenseVolume3D& vol, uint32_t inputDim, uint32_t outputDim)
    : vol_(vol), inputDim_(inputDim), outputDim_(outputDim)
{
    for (uint32_t z = 0; z < vol.dimZ; ++z) {
        for (uint32_t y = 0; y < vol.dimY; ++y) {
            for (uint32_t x = 0; x < vol.dimX; ++x) {
                const float v = vol.at(x, y, z, 0u);
                if (vol.mode == NrmMode::Volumetric ? (v > 0.002f) : (std::abs(v) < 0.28f)) {
                    active_.push_back(x | (y << 10u) | (z << 20u));
                }
            }
        }
    }
}

void TrainingSampler::drawRange(uint32_t begin, uint32_t end, float activeRatio, cynnl::Rng& rng,
                                std::vector<float>& inputs, std::vector<float>& targets) const
{
    const float invX = 1.0f / static_cast<float>(std::max(vol_.dimX - 1u, 1u));
    const float invY = 1.0f / static_cast<float>(std::max(vol_.dimY - 1u, 1u));
    const float invZ = 1.0f / static_cast<float>(std::max(vol_.dimZ - 1u, 1u));
    const float invSdfScale = 1.0f / std::max(vol_.surface.sdfScale, 1e-6f);

    float value[8] = {};
    for (uint32_t i = begin; i < end; ++i) {
        Vec3 u{};
        if (!active_.empty() && rng.nextUniform01() < activeRatio) {
            const uint32_t packed = active_[rng.nextU32() % static_cast<uint32_t>(active_.size())];
            // Anywhere around the voxel: the trilinear field is learned, not its nodes only.
            const float jx = (rng.nextUniform01() - 0.5f) * 1.5f;
            const float jy = (rng.nextUniform01() - 0.5f) * 1.5f;
            const float jz = (rng.nextUniform01() - 0.5f) * 1.5f;
            u.x = std::clamp((static_cast<float>(packed & 0x3FFu) + jx) * invX, 0.0f, 1.0f);
            u.y = std::clamp((static_cast<float>((packed >> 10u) & 0x3FFu) + jy) * invY, 0.0f, 1.0f);
            u.z = std::clamp((static_cast<float>((packed >> 20u) & 0x3FFu) + jz) * invZ, 0.0f, 1.0f);
        } else {
            u.x = rng.nextUniform01();
            u.y = rng.nextUniform01();
            u.z = rng.nextUniform01();
        }

        float* in = &inputs[static_cast<size_t>(i) * inputDim_];
        in[0] = u.x;
        in[1] = u.y;
        in[2] = u.z;
        if (inputDim_ >= 6u) {
            // Random unit view direction for SH2
            const float z = rng.nextUniform(-1.0f, 1.0f);
            const float phi = rng.nextUniform(0.0f, 6.2831853f);
            const float r = std::sqrt(std::max(0.0f, 1.0f - z * z));
            in[3] = r * std::cos(phi);
            in[4] = r * std::sin(phi);
            in[5] = z;
        }

        vol_.sampleTrilinear(u, value);
        float* target = &targets[static_cast<size_t>(i) * outputDim_];
        if (vol_.mode == NrmMode::Volumetric) {
            for (uint32_t c = 0; c < outputDim_; ++c) {
                target[c] = (c < vol_.channels) ? value[c] : 0.0f;
            }
        } else {
            target[0] = value[0] * invSdfScale;
        }
    }
}

void TrainingSampler::draw(uint32_t count, float activeRatio, cynnl::Rng& rng,
                           std::vector<float>& inputs, std::vector<float>& targets) const
{
    inputs.resize(static_cast<size_t>(count) * inputDim_);
    targets.resize(static_cast<size_t>(count) * outputDim_);
    drawRange(0u, count, activeRatio, rng, inputs, targets);
}

void TrainingSampler::drawParallel(uint32_t count, float activeRatio, uint64_t seed,
                                   std::vector<float>& inputs, std::vector<float>& targets) const
{
    inputs.resize(static_cast<size_t>(count) * inputDim_);
    targets.resize(static_cast<size_t>(count) * outputDim_);
    // One random sequence per block of samples, and blocks that do not depend on the threads. Its start is
    // drawn too: Rng moves by a constant step, so starts at a multiple of this step, or close to one,
    // would give the same numbers to several blocks.
    constexpr uint32_t kBlock = 256u;
    const uint64_t base = cynnl::Rng(seed).nextU64();
    cynnl::parallelFor((count + kBlock - 1u) / kBlock, [&](uint32_t b0, uint32_t b1, uint32_t) {
        for (uint32_t b = b0; b < b1; ++b) {
            cynnl::Rng rng(cynnl::Rng(base + b).nextU64());
            drawRange(b * kBlock, std::min((b + 1u) * kBlock, count), activeRatio, rng, inputs, targets);
        }
    }, 1u);
}

double fieldPsnrDb(const cynnl::CpuNetwork& net, std::span<const float> inputs, std::span<const float> targets) {
    std::vector<float> predicted(targets.size(), 0.0f);
    net.infer(inputs, predicted, static_cast<uint32_t>(inputs.size() / net.inputDim()), /*useEma=*/true,
              cynnl::CpuPrecisionMode::Fp16Emulated);

    double sumSq = 0.0;
    double maxVal = 1.0;
    for (size_t i = 0; i < targets.size(); ++i) {
        const double t = static_cast<double>(targets[i]);
        const double diff = t - static_cast<double>(predicted[i]);
        sumSq += diff * diff;
        maxVal = std::max(maxVal, std::abs(t));
    }
    const double mse = sumSq / static_cast<double>(std::max<size_t>(targets.size(), 1u));
    return (mse > 1e-12) ? (10.0 * std::log10((maxVal * maxVal) / mse)) : 99.0;
}

} // namespace cynrm::detail
