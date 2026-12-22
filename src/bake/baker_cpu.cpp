// Copyright (c) 2026 CyNRM Contributors
// SPDX-License-Identifier: MIT

#include "cynrm/bake/baker.hpp"
#include "cynrm/core/config.hpp"
#include "training_samples.hpp"

#include "cynnl/core/network.hpp"

#include <algorithm>
#include <chrono>
#include <vector>

namespace cynrm {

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

    const detail::TrainingSampler sampler(volume, net->inputDim(), net->outputDim());
    const uint32_t batchSize = std::max(options.batchSize, 64u);

    std::vector<float> inBatch;
    std::vector<float> tgtBatch;
    cynnl::Rng rng(options.seed + 101ull);

    float lastLoss = 0.0f;
    uint32_t failedSteps = 0;
    Status trainError = Status::success();
    for (uint32_t step = 0; step < options.trainSteps; ++step) {
        sampler.draw(batchSize, options.activeSampleRatio, rng, inBatch, tgtBatch);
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

    // Fresh samples
    cynnl::Rng evalRng(options.seed ^ 0xA5A5A5A5ull);
    sampler.draw(8192u, 0.75f, evalRng, inBatch, tgtBatch);

    BakeResult result;
    result.asset = std::move(asset);
    result.report.finalLoss = lastLoss;
    result.report.fieldPsnrDb = detail::fieldPsnrDb(*net, inBatch, tgtBatch);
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
