// Copyright (c) 2026 CyNRM Contributors
// SPDX-License-Identifier: MIT

#include "cynrm/bake/baker.hpp"
#include "cynrm/core/config.hpp"

#include "cynnl/core/network.hpp"
#include "cynnl/core/thread_pool.hpp"
#include "cynnl/vk/buffer.hpp"
#include "cynnl/vk/network.hpp"

#if defined(CYNRM_BAKE_HAS_VK_HEADLESS) && CYNRM_BAKE_HAS_VK_HEADLESS
#include "cynnl/vk/headless_host.hpp"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <vector>

namespace cynrm {

#if defined(CYNRM_BAKE_HAS_VK_HEADLESS) && CYNRM_BAKE_HAS_VK_HEADLESS

namespace {

std::vector<uint32_t> collectActiveVoxelsGpu(const DenseVolume3D& vol) {
    std::vector<uint32_t> active;
    for (uint32_t z = 0; z < vol.dimZ; ++z) {
        for (uint32_t y = 0; y < vol.dimY; ++y) {
            for (uint32_t x = 0; x < vol.dimX; ++x) {
                const bool ok = (vol.mode == NrmMode::Volumetric)
                    ? (vol.at(x, y, z, 0u) > 0.002f)
                    : (std::abs(vol.at(x, y, z, 0u)) < 0.28f);
                if (ok) {
                    active.push_back(x | (y << 10u) | (z << 20u));
                }
            }
        }
    }
    return active;
}

void generateSamplePoolParallel(const DenseVolume3D& vol,
                                const std::vector<uint32_t>& active,
                                uint32_t sampleCount,
                                uint32_t inputDim,
                                uint32_t outputDim,
                                float activeRatio,
                                uint64_t seed,
                                std::vector<float>& inPool,
                                std::vector<float>& tgtPool)
{
    inPool.resize(static_cast<size_t>(sampleCount) * inputDim);
    tgtPool.resize(static_cast<size_t>(sampleCount) * outputDim);

    const float invX = 1.0f / static_cast<float>(std::max(vol.dimX - 1u, 1u));
    const float invY = 1.0f / static_cast<float>(std::max(vol.dimY - 1u, 1u));
    const float invZ = 1.0f / static_cast<float>(std::max(vol.dimZ - 1u, 1u));
    const float invSdfScale = 1.0f / std::max(vol.surface.sdfScale, 1e-6f);

    cynnl::parallelFor(sampleCount, [&](uint32_t s0, uint32_t s1, uint32_t workerIdx) {
        cynnl::Rng rng(seed ^ (static_cast<uint64_t>(s0) * 0x9E3779B97F4A7C15ull) ^ (workerIdx + 1u));
        float sampleVal[8] = {};
        for (uint32_t i = s0; i < s1; ++i) {
            Vec3 u{};
            if (!active.empty() && rng.nextUniform01() < activeRatio) {
                const uint32_t packed = active[rng.nextU32() % static_cast<uint32_t>(active.size())];
                const uint32_t vx = packed & 0x3FFu;
                const uint32_t vy = (packed >> 10u) & 0x3FFu;
                const uint32_t vz = (packed >> 20u) & 0x3FFu;
                u.x = std::clamp((static_cast<float>(vx) + (rng.nextUniform01() - 0.5f) * 1.5f) * invX, 0.0f, 1.0f);
                u.y = std::clamp((static_cast<float>(vy) + (rng.nextUniform01() - 0.5f) * 1.5f) * invY, 0.0f, 1.0f);
                u.z = std::clamp((static_cast<float>(vz) + (rng.nextUniform01() - 0.5f) * 1.5f) * invZ, 0.0f, 1.0f);
            } else {
                u.x = rng.nextUniform01();
                u.y = rng.nextUniform01();
                u.z = rng.nextUniform01();
            }

            float* dstIn = &inPool[static_cast<size_t>(i) * inputDim];
            dstIn[0] = u.x;
            dstIn[1] = u.y;
            dstIn[2] = u.z;
            if (inputDim >= 6u) {
                const float z = rng.nextUniform(-1.0f, 1.0f);
                const float phi = rng.nextUniform(0.0f, 6.2831853f);
                const float r = std::sqrt(std::max(0.0f, 1.0f - z * z));
                dstIn[3] = r * std::cos(phi);
                dstIn[4] = r * std::sin(phi);
                dstIn[5] = z;
            }

            vol.sampleTrilinear(u, sampleVal);
            float* dstTgt = &tgtPool[static_cast<size_t>(i) * outputDim];
            if (vol.mode == NrmMode::Volumetric) {
                for (uint32_t c = 0; c < outputDim; ++c) {
                    dstTgt[c] = (c < vol.channels) ? sampleVal[c] : 0.0f;
                }
            } else {
                dstTgt[0] = sampleVal[0] * invSdfScale;
            }
        }
    });
}

} // namespace

Result<BakeResult> bakeVolumeGpu(const DenseVolume3D& volume, const BakeOptions& options) {
    if (!volume.valid()) {
        return Status::error(StatusCode::InvalidArgument, "Cannot GPU-bake invalid DenseVolume3D");
    }
    if (const char* reason = invalidParametersReason(volume.mode, volume.aabb, volume.volumetric, volume.surface)) {
        return Status::error(StatusCode::InvalidArgument, std::string("Cannot GPU-bake this volume: ") + reason);
    }

    const auto tStart = std::chrono::steady_clock::now();

    cynnl::vk::HeadlessHostOptions hostOpts{};
    hostOpts.deviceNameFilter = options.vkDeviceFilter;
    auto hostRes = cynnl::vk::HeadlessHost::create(hostOpts);
    if (!hostRes.ok()) {
        return hostRes.status();
    }
    auto& host = *hostRes.value();

    auto netCfg = makeNetworkConfig(volume.mode, options.preset, options.viewDependent, options.seed);
    if (options.learningRate > 0.0f) {
        netCfg.optimizer.learningRate = options.learningRate;
        netCfg.optimizer.encodingLearningRate = options.learningRate * 1.35f;
    }

    auto cpuNetRes = cynnl::CpuNetwork::create(netCfg);
    if (!cpuNetRes.ok()) return cpuNetRes.status();
    auto cpuNet = std::make_shared<cynnl::CpuNetwork>(std::move(cpuNetRes.value()));

    const uint32_t batchSize = std::max(options.batchSize, 256u);
    const auto& caps = host.ctx().capabilities();
    cynnl::vk::VkNetworkCreateInfo vkCi{};
    vkCi.config = netCfg;
    vkCi.maxBatchSize = batchSize;
    vkCi.enableTraining = true;
    // Prefer CoopMat training when native wave32 + HW FP32 atomics + FP32 accum are available;
    // otherwise use universal GpuFp16 training (reliable across all wave64 / CAS-atomic GPUs).
    vkCi.trainBackend = (caps.canUseCoopMat16x16x16 && caps.coopMatSupportsFp32Accum &&
                         caps.subgroupSize == 32u && caps.supportsFloat32AtomicAdd)
        ? cynnl::ExecutionBackend::Auto
        : cynnl::ExecutionBackend::GpuFp16;
    vkCi.inferBackend = cynnl::ExecutionBackend::Auto;

    auto vkNetRes = cynnl::vk::VkNetwork::create(host.ctx(), vkCi);
    if (!vkNetRes.ok()) return vkNetRes.status();
    auto& vkNet = vkNetRes.value();

    if (auto st = vkNet.uploadFromCpu(host.queue(), host.commandPool(), *cpuNet); !st.ok()) {
        return st;
    }

    const uint32_t inDim = cpuNet->inputDim();
    const uint32_t outDim = cpuNet->outputDim();
    const uint32_t poolBatches = 16u;
    const uint64_t alignBytes = std::max<uint64_t>(host.ctx().limits().minStorageBufferOffsetAlignment, 256ull);
    const uint64_t inBatchBytes = cynnl::alignUp64(static_cast<uint64_t>(batchSize) * inDim * sizeof(float), alignBytes);
    const uint64_t tgtBatchBytes = cynnl::alignUp64(static_cast<uint64_t>(batchSize) * outDim * sizeof(float), alignBytes);

    auto inBufRes = cynnl::vk::GpuBuffer::create(
        host.ctx(), inBatchBytes * poolBatches,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (!inBufRes.ok()) return inBufRes.status();
    auto tgtBufRes = cynnl::vk::GpuBuffer::create(
        host.ctx(), tgtBatchBytes * poolBatches,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (!tgtBufRes.ok()) return tgtBufRes.status();

    auto stgInRes = cynnl::vk::GpuBuffer::create(
        host.ctx(), inBatchBytes * poolBatches,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!stgInRes.ok()) return stgInRes.status();
    auto stgTgtRes = cynnl::vk::GpuBuffer::create(
        host.ctx(), tgtBatchBytes * poolBatches,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!stgTgtRes.ok()) return stgTgtRes.status();

    const auto active = collectActiveVoxelsGpu(volume);
    std::vector<float> inPool, tgtPool;
    std::vector<uint8_t> packedIn(static_cast<size_t>(inBatchBytes * poolBatches), 0u);
    std::vector<uint8_t> packedTgt(static_cast<size_t>(tgtBatchBytes * poolBatches), 0u);

    const uint32_t stepsPerEpoch = std::min(options.trainSteps, 128u);
    uint32_t stepDone = 0u;
    uint32_t epoch = 0u;

    while (stepDone < options.trainSteps) {
        generateSamplePoolParallel(volume, active, batchSize * poolBatches, inDim, outDim,
                                   options.activeSampleRatio, options.seed + epoch * 7919ull,
                                   inPool, tgtPool);

        for (uint32_t b = 0; b < poolBatches; ++b) {
            std::memcpy(packedIn.data() + b * inBatchBytes,
                        inPool.data() + static_cast<size_t>(b) * batchSize * inDim,
                        static_cast<size_t>(batchSize) * inDim * sizeof(float));
            std::memcpy(packedTgt.data() + b * tgtBatchBytes,
                        tgtPool.data() + static_cast<size_t>(b) * batchSize * outDim,
                        static_cast<size_t>(batchSize) * outDim * sizeof(float));
        }

        if (auto st = stgInRes.value().uploadHost(packedIn.data(), packedIn.size()); !st.ok()) return st;
        if (auto st = stgTgtRes.value().uploadHost(packedTgt.data(), packedTgt.size()); !st.ok()) return st;

        const uint32_t chunkSteps = std::min(stepsPerEpoch, options.trainSteps - stepDone);
        Status trainSt = Status::success();
        auto subSt = host.submitAndWait([&](VkCommandBuffer cmd) {
            VkBufferCopy cpIn{0, 0, inBatchBytes * poolBatches};
            VkBufferCopy cpTgt{0, 0, tgtBatchBytes * poolBatches};
            host.ctx().table().vkCmdCopyBuffer(cmd, stgInRes.value().handle(), inBufRes.value().handle(), 1, &cpIn);
            host.ctx().table().vkCmdCopyBuffer(cmd, stgTgtRes.value().handle(), tgtBufRes.value().handle(), 1, &cpTgt);
            host.ctx().barrierTransferToCompute(cmd);

            for (uint32_t s = 0; s < chunkSteps; ++s) {
                const uint32_t b = (stepDone + s) % poolBatches;
                trainSt = vkNet.recordTrainStep(
                    cmd,
                    inBufRes.value().slice(b * inBatchBytes, static_cast<uint64_t>(batchSize) * inDim * sizeof(float)),
                    tgtBufRes.value().slice(b * tgtBatchBytes, static_cast<uint64_t>(batchSize) * outDim * sizeof(float)),
                    batchSize, 0u);
                if (!trainSt.ok()) break;
            }
        });
        if (!subSt.ok()) return subSt;
        if (!trainSt.ok()) return trainSt;

        stepDone += chunkSteps;
        ++epoch;
    }

    auto lossRes = vkNet.readLastLoss(host.queue(), host.commandPool());
    const float lastLoss = lossRes.ok() ? lossRes.value() : 0.0f;

    if (auto st = vkNet.downloadToCpu(host.queue(), host.commandPool(), *cpuNet); !st.ok()) {
        return st;
    }

    if (netCfg.ema.enabled) {
        cpuNet->mlpMasterParams() = cpuNet->mlpEmaParams();
        cpuNet->encMasterParams() = cpuNet->encEmaParams();
        cpuNet->syncDerivedWeights();
    }

    Result<OccupancyMajorantGrid3D> occRes = (volume.mode == NrmMode::Volumetric)
        ? OccupancyMajorantGrid3D::buildFromDenseVolume(volume, options.occupancyGridDim)
        : OccupancyMajorantGrid3D::buildFromSdfGrid(volume, volume.aabb, options.occupancyGridDim);
    if (!occRes.ok()) return occRes.status();

    NrmAsset asset;
    asset.mode = volume.mode;
    asset.preset = options.preset;
    asset.aabb = volume.aabb;
    asset.volumetric = volume.volumetric;
    asset.surface = volume.surface;
    asset.sourceMeta = {volume.dimX, volume.dimY, volume.dimZ, volume.channels, volume.denseFp16ByteSize()};
    asset.occupancyGrid = std::move(occRes.value());
    asset.network = cpuNet;

    const auto tEnd = std::chrono::steady_clock::now();
    const double elapsedMs = std::chrono::duration<double, std::milli>(tEnd - tStart).count();

    auto serializedRes = serializeNrmAsset(asset, options.compactForInference);
    if (!serializedRes.ok()) return serializedRes.status();

    // Compute field PSNR on 8192 fresh validation samples
    std::vector<float> evalIn, evalTgt;
    generateSamplePoolParallel(volume, active, 8192u, inDim, outDim, 0.75f, options.seed ^ 0xA5A5A5A5ull, evalIn, evalTgt);
    std::vector<float> evalPred(static_cast<size_t>(8192u) * outDim, 0.0f);
    cpuNet->infer(evalIn, evalPred, 8192u, true, cynnl::CpuPrecisionMode::Fp16Emulated);

    double sumSq = 0.0;
    double maxVal = 1.0;
    for (size_t i = 0; i < evalTgt.size(); ++i) {
        const double diff = static_cast<double>(evalTgt[i]) - static_cast<double>(evalPred[i]);
        sumSq += diff * diff;
        if (std::abs(evalTgt[i]) > maxVal) maxVal = std::abs(evalTgt[i]);
    }
    const double mse = sumSq / static_cast<double>(std::max<size_t>(evalTgt.size(), 1u));
    const double psnr = (mse > 1e-12) ? (10.0 * std::log10((maxVal * maxVal) / mse)) : 99.0;

    BakeResult result;
    result.asset = std::move(asset);
    result.report.finalLoss = lastLoss;
    result.report.fieldPsnrDb = psnr;
    result.report.denseFp16Bytes = volume.denseFp16ByteSize();
    result.report.cynrmBytes = serializedRes.value().size();
    result.report.compressionRatio = result.report.cynrmBytes > 0
        ? static_cast<double>(result.report.denseFp16Bytes) / static_cast<double>(result.report.cynrmBytes)
        : 1.0;
    result.report.emptyCellPercent = static_cast<double>(result.asset.occupancyGrid.emptyCellFraction()) * 100.0;
    result.report.trainingTimeMs = elapsedMs;
    result.report.backendUsed = std::string("gpu (") + host.ctx().capabilities().deviceName + " / " +
                                cynnl::executionBackendName(vkNet.activeTrainBackend()) + ")";
    return result;
}

#else

Result<BakeResult> bakeVolumeGpu(const DenseVolume3D&, const BakeOptions&) {
    return Status::error(StatusCode::Unsupported, "bakeVolumeGpu requires cynnl::vk_headless");
}

#endif

} // namespace cynrm
