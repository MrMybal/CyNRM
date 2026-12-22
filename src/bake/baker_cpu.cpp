// Copyright (c) 2026 CyNRM Contributors
// SPDX-License-Identifier: MIT

#include "cynrm/bake/baker.hpp"
#include "cynrm/core/config.hpp"

#include "cynnl/core/network.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <vector>

namespace cynrm {

namespace {

struct ActiveVoxelList {
    std::vector<uint32_t> indices; // packed (x | (y << 10) | (z << 20))
};

ActiveVoxelList collectActiveVoxels(const DenseVolume3D& vol) {
    ActiveVoxelList list;
    const uint32_t dx = vol.dimX;
    const uint32_t dy = vol.dimY;
    const uint32_t dz = vol.dimZ;

    for (uint32_t z = 0; z < dz; ++z) {
        for (uint32_t y = 0; y < dy; ++y) {
            for (uint32_t x = 0; x < dx; ++x) {
                bool active = false;
                if (vol.mode == NrmMode::Volumetric) {
                    active = (vol.at(x, y, z, 0u) > 0.002f);
                } else {
                    active = (std::abs(vol.at(x, y, z, 0u)) < 0.28f);
                }
                if (active) {
                    list.indices.push_back(x | (y << 10u) | (z << 20u));
                }
            }
        }
    }
    return list;
}

void fillTrainingBatch(const DenseVolume3D& vol,
                       const ActiveVoxelList& active,
                       uint32_t batchSize,
                       uint32_t inputDim,
                       uint32_t outputDim,
                       float activeRatio,
                       cynnl::Rng& rng,
                       std::vector<float>& inBatch,
                       std::vector<float>& tgtBatch)
{
    inBatch.resize(static_cast<size_t>(batchSize) * inputDim);
    tgtBatch.resize(static_cast<size_t>(batchSize) * outputDim);

    const float invX = 1.0f / static_cast<float>(std::max(vol.dimX - 1u, 1u));
    const float invY = 1.0f / static_cast<float>(std::max(vol.dimY - 1u, 1u));
    const float invZ = 1.0f / static_cast<float>(std::max(vol.dimZ - 1u, 1u));
    const float invSdfScale = 1.0f / std::max(vol.surface.sdfScale, 1e-6f);

    float sampleVal[8] = {};
    for (uint32_t i = 0; i < batchSize; ++i) {
        Vec3 u{};
        if (!active.indices.empty() && rng.nextUniform01() < activeRatio) {
            const uint32_t packed = active.indices[rng.nextU32() % static_cast<uint32_t>(active.indices.size())];
            const uint32_t vx = packed & 0x3FFu;
            const uint32_t vy = (packed >> 10u) & 0x3FFu;
            const uint32_t vz = (packed >> 20u) & 0x3FFu;
            // Sub-voxel jitter for continuous trilinear field supervision
            const float jx = (rng.nextUniform01() - 0.5f) * 1.5f;
            const float jy = (rng.nextUniform01() - 0.5f) * 1.5f;
            const float jz = (rng.nextUniform01() - 0.5f) * 1.5f;
            u.x = std::clamp((static_cast<float>(vx) + jx) * invX, 0.0f, 1.0f);
            u.y = std::clamp((static_cast<float>(vy) + jy) * invY, 0.0f, 1.0f);
            u.z = std::clamp((static_cast<float>(vz) + jz) * invZ, 0.0f, 1.0f);
        } else {
            u.x = rng.nextUniform01();
            u.y = rng.nextUniform01();
            u.z = rng.nextUniform01();
        }

        float* dstIn = &inBatch[static_cast<size_t>(i) * inputDim];
        dstIn[0] = u.x;
        dstIn[1] = u.y;
        dstIn[2] = u.z;
        if (inputDim >= 6u) {
            // Random unit view direction for SH2
            const float z = rng.nextUniform(-1.0f, 1.0f);
            const float phi = rng.nextUniform(0.0f, 6.2831853f);
            const float r = std::sqrt(std::max(0.0f, 1.0f - z * z));
            dstIn[3] = r * std::cos(phi);
            dstIn[4] = r * std::sin(phi);
            dstIn[5] = z;
        }

        vol.sampleTrilinear(u, sampleVal);
        float* dstTgt = &tgtBatch[static_cast<size_t>(i) * outputDim];
        if (vol.mode == NrmMode::Volumetric) {
            for (uint32_t c = 0; c < outputDim; ++c) {
                dstTgt[c] = (c < vol.channels) ? sampleVal[c] : 0.0f;
            }
        } else {
            dstTgt[0] = sampleVal[0] * invSdfScale;
        }
    }
}

double evaluateFieldPsnr(const DenseVolume3D& vol,
                         const cynnl::CpuNetwork& net,
                         const ActiveVoxelList& active,
                         uint64_t seed)
{
    constexpr uint32_t kEvalSamples = 8192u;
    cynnl::Rng rng(seed ^ 0xA5A5A5A5ull);
    const uint32_t inDim = net.inputDim();
    const uint32_t outDim = net.outputDim();

    std::vector<float> inBuf;
    std::vector<float> tgtBuf;
    fillTrainingBatch(vol, active, kEvalSamples, inDim, outDim, 0.75f, rng, inBuf, tgtBuf);

    std::vector<float> predBuf(static_cast<size_t>(kEvalSamples) * outDim, 0.0f);
    net.infer(inBuf, predBuf, kEvalSamples, /*useEma=*/true, cynnl::CpuPrecisionMode::Fp16Emulated);

    double sumSq = 0.0;
    double maxVal = 1.0;
    for (size_t i = 0; i < tgtBuf.size(); ++i) {
        const double t = static_cast<double>(tgtBuf[i]);
        const double p = static_cast<double>(predBuf[i]);
        const double diff = t - p;
        sumSq += diff * diff;
        if (std::abs(t) > maxVal) {
            maxVal = std::abs(t);
        }
    }
    const double mse = sumSq / static_cast<double>(std::max<size_t>(tgtBuf.size(), 1u));
    return (mse > 1e-12) ? (10.0 * std::log10((maxVal * maxVal) / mse)) : 99.0;
}

} // namespace

Result<BakeResult> bakeVolumeCpu(const DenseVolume3D& volume, const BakeOptions& options) {
    if (!volume.valid()) {
        return Status::error(StatusCode::InvalidArgument, "Cannot bake invalid DenseVolume3D");
    }
    if (const char* reason = invalidParametersReason(volume.mode, volume.aabb, volume.volumetric, volume.surface)) {
        return Status::error(StatusCode::InvalidArgument, std::string("Cannot bake this volume: ") + reason);
    }

    const auto tStart = std::chrono::steady_clock::now();

    auto netCfg = makeNetworkConfig(volume.mode, options.preset, options.viewDependent, options.seed);
    if (options.learningRate > 0.0f) {
        netCfg.optimizer.learningRate = options.learningRate;
        netCfg.optimizer.encodingLearningRate = options.learningRate * 1.35f;
    }

    auto netRes = cynnl::CpuNetwork::create(netCfg);
    if (!netRes.ok()) {
        return netRes.status();
    }
    auto net = std::make_shared<cynnl::CpuNetwork>(std::move(netRes.value()));

    const ActiveVoxelList active = collectActiveVoxels(volume);
    const uint32_t inDim = net->inputDim();
    const uint32_t outDim = net->outputDim();
    const uint32_t batchSize = std::max(options.batchSize, 64u);

    std::vector<float> inBatch;
    std::vector<float> tgtBatch;
    cynnl::Rng rng(options.seed + 101ull);

    float lastLoss = 0.0f;
    uint32_t failedSteps = 0;
    Status trainError = Status::success();
    for (uint32_t step = 0; step < options.trainSteps; ++step) {
        fillTrainingBatch(volume, active, batchSize, inDim, outDim,
                          options.activeSampleRatio, rng, inBatch, tgtBatch);
        auto lossRes = net->tryTrainStep(inBatch, tgtBatch, batchSize, 0u);
        if (lossRes.ok()) {
            lastLoss = lossRes.value();
        } else {
            // This step changed nothing: the training goes on with the next samples.
            ++failedSteps;
            trainError = lossRes.status();
        }
    }
    if (failedSteps > 0u && failedSteps == options.trainSteps) {
        return trainError; // the network is not trained at all
    }

    // Bake EMA weights into master & derived FP16/INT8 weights so compact .cynrm saves the EMA weights cleanly.
    if (netCfg.ema.enabled) {
        net->mlpMasterParams() = net->mlpEmaParams();
        net->encMasterParams() = net->encEmaParams();
        net->syncDerivedWeights();
    }

    // Build conservative OccupancyMajorantGrid3D
    Result<OccupancyMajorantGrid3D> occRes = (volume.mode == NrmMode::Volumetric)
        ? OccupancyMajorantGrid3D::buildFromDenseVolume(volume, options.occupancyGridDim)
        : OccupancyMajorantGrid3D::buildFromSdfGrid(volume, volume.aabb, options.occupancyGridDim);
    if (!occRes.ok()) {
        return occRes.status();
    }

    NrmAsset asset;
    asset.mode = volume.mode;
    asset.preset = options.preset;
    asset.aabb = volume.aabb;
    asset.volumetric = volume.volumetric;
    asset.surface = volume.surface;
    asset.sourceMeta.dimX = volume.dimX;
    asset.sourceMeta.dimY = volume.dimY;
    asset.sourceMeta.dimZ = volume.dimZ;
    asset.sourceMeta.channels = volume.channels;
    asset.sourceMeta.denseFp16Bytes = volume.denseFp16ByteSize();
    asset.occupancyGrid = std::move(occRes.value());
    asset.network = net;

    const auto tEnd = std::chrono::steady_clock::now();
    const double elapsedMs = std::chrono::duration<double, std::milli>(tEnd - tStart).count();

    auto serializedRes = serializeNrmAsset(asset, options.compactForInference);
    if (!serializedRes.ok()) {
        return serializedRes.status();
    }

    BakeResult result;
    result.asset = std::move(asset);
    result.report.finalLoss = lastLoss;
    result.report.fieldPsnrDb = evaluateFieldPsnr(volume, *result.asset.network, active, options.seed);
    result.report.denseFp16Bytes = volume.denseFp16ByteSize();
    result.report.cynrmBytes = serializedRes.value().size();
    result.report.compressionRatio = result.report.cynrmBytes > 0
        ? static_cast<double>(result.report.denseFp16Bytes) / static_cast<double>(result.report.cynrmBytes)
        : 1.0;
    result.report.emptyCellPercent = static_cast<double>(result.asset.occupancyGrid.emptyCellFraction()) * 100.0;
    result.report.trainingTimeMs = elapsedMs;
    result.report.backendUsed = "cpu";
    return result;
}

Result<BakeResult> bakeVolume(const DenseVolume3D& volume, const BakeOptions& options) {
    if (options.backend == BakeBackend::Cpu) {
        return bakeVolumeCpu(volume, options);
    }
#if defined(CYNRM_BAKE_HAS_VULKAN) && CYNRM_BAKE_HAS_VULKAN
    if (options.backend == BakeBackend::Gpu) {
        return bakeVolumeGpu(volume, options);
    }
    // Auto: try GPU first, fall back to CPU on headless/no-GPU machines.
    auto gpuRes = bakeVolumeGpu(volume, options);
    if (gpuRes.ok()) {
        return gpuRes;
    }
    return bakeVolumeCpu(volume, options);
#else
    if (options.backend == BakeBackend::Gpu) {
        return Status::error(StatusCode::Unsupported, "CyNRM was built with CYNRM_ENABLE_VULKAN=OFF; GPU baking unavailable");
    }
    return bakeVolumeCpu(volume, options);
#endif
}

} // namespace cynrm
