// Copyright (c) 2026 CyNRM Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynrm/core/format.hpp"
#include "cynrm/core/procedural.hpp"
#include "cynrm/core/types.hpp"

#include <cstdint>
#include <string>

namespace cynrm {

enum class BakeBackend : uint32_t {
    Auto = 0,
    Cpu  = 1,
    Gpu  = 2
};

struct BakeOptions {
    QualityPreset preset = QualityPreset::Balanced2x32;
    BakeBackend backend = BakeBackend::Auto;
    uint32_t trainSteps = 600;
    uint32_t batchSize = 4096;
    uint32_t occupancyGridDim = 32; // 32^3 (32 KiB) or 64^3 (256 KiB)
    float activeSampleRatio = 0.85f;
    float learningRate = 0.0f;      // 0 = preset default
    bool viewDependent = false;
    bool compactForInference = true;
    // Same seed, same training samples, on any machine. What the training does with them can still vary:
    // the CPU one with cynnl::threadCount(), the GPU one from one run to the next (it adds the gradients
    // of the hash grid with float atomics). Do not use the bytes of a bake as a cache key: use its inputs.
    uint64_t seed = 42ull;
    std::string vkDeviceFilter;     // optional GPU substring for GPU backend
};

struct BakeReport {
    float finalLoss = 0.0f;
    double fieldPsnrDb = 0.0;       // PSNR on active + uniform validation samples
    uint64_t denseFp16Bytes = 0;    // Reference dense FP16 volume size
    uint64_t cynrmBytes = 0;        // Serialized .cynrm size
    double compressionRatio = 1.0;  // denseFp16Bytes / cynrmBytes
    double emptyCellPercent = 0.0;  // % of OccupancyMajorantGrid3D cells skipped
    double trainingTimeMs = 0.0;
    std::string backendUsed;
};

struct BakeResult {
    NrmAsset asset;
    BakeReport report;
};

// Always available (CPU-only headless CI safe).
[[nodiscard]] Result<BakeResult> bakeVolumeCpu(const DenseVolume3D& volume,
                                               const BakeOptions& options = {});

#if defined(CYNRM_BAKE_HAS_VULKAN) && CYNRM_BAKE_HAS_VULKAN
// GPU-accelerated baking via CyNNL 0.4.0 VkNetwork (uses Vulkan compute training).
[[nodiscard]] Result<BakeResult> bakeVolumeGpu(const DenseVolume3D& volume,
                                               const BakeOptions& options = {});
#endif

// Dispatches according to options.backend (Auto tries GPU when available, else CPU).
[[nodiscard]] Result<BakeResult> bakeVolume(const DenseVolume3D& volume,
                                            const BakeOptions& options = {});

} // namespace cynrm
