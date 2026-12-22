// Copyright (c) 2026 CyNRM Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynrm/core/format.hpp"
#include "cynrm/core/procedural.hpp"
#include "cynrm/core/types.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <vector>

namespace cynrm {

struct VolumetricFrameOutput {
    uint32_t width = 0;
    uint32_t height = 0;
    // RGBA FP32 per pixel: RGB = composited/in-scattered radiance, A = transmittance T in [0, 1]
    // (or final composited color in `compositedRgb`).
    std::vector<Vec4> radianceTransmittance;
    std::vector<Vec3> compositedRgb;
    std::vector<uint32_t> stepCounts;
    double avgStepsPerPixel = 0.0;
    double avgSkippedCellsPerPixel = 0.0;
    // Not ok: the network could not be evaluated, or the asset is not a volume. The image keeps its size
    // but means nothing.
    Status status = Status::success();
};

struct SurfaceFrameOutput {
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<float> hitDepth;        // linear/ray depth, or +inf / farPlane on miss
    std::vector<Vec3> worldNormal;      // unit normal on hit, {0,0,0} on miss
    std::vector<uint8_t> hitMask;       // 1 = hit, 0 = miss
    std::vector<uint32_t> stepCounts;
    std::vector<Vec3> shadedRgb;        // simple normal/key-light visualization for PPM dumps
    double avgStepsPerPixel = 0.0;
    uint32_t totalHits = 0;
    Status status = Status::success();  // as in VolumetricFrameOutput
};

// Optional scene linear depth buffer for Early-Z occlusion (size = width * height, or empty for no occlusion).
// Convention: ray distance t along the camera ray (or linear depth; matches ray parameter t).
struct SceneDepthView {
    std::span<const float> depth; // empty = infinite depth (farPlane)
    [[nodiscard]] float at(uint32_t idx, float fallback) const noexcept {
        return idx < depth.size() ? depth[idx] : fallback;
    }
};

// Ground-truth raymarching directly on a DenseVolume3D (Mode 1 & Mode 2).
[[nodiscard]] VolumetricFrameOutput renderDenseVolumeCpu(const DenseVolume3D& vol,
                                                         const OccupancyMajorantGrid3D* occGrid,
                                                         const CameraParams& camera,
                                                         uint32_t width, uint32_t height,
                                                         const RaymarchSettings& settings = {},
                                                         SceneDepthView sceneDepth = {});

[[nodiscard]] SurfaceFrameOutput renderDenseSdfCpu(const DenseVolume3D& sdfVol,
                                                   const OccupancyMajorantGrid3D* occGrid,
                                                   const CameraParams& camera,
                                                   uint32_t width, uint32_t height,
                                                   const RaymarchSettings& settings = {},
                                                   SceneDepthView sceneDepth = {});

// CPU neural raymarching session (zero Vulkan dependency, uses CyNNL CpuNetwork + CpuInferWorkspace).
class CpuNrmSession {
public:
    CpuNrmSession() = default;

    static Result<CpuNrmSession> create(NrmAsset asset);

    [[nodiscard]] const NrmAsset& asset() const noexcept { return asset_; }

    [[nodiscard]] VolumetricFrameOutput renderVolumetric(const CameraParams& camera,
                                                         uint32_t width, uint32_t height,
                                                         const RaymarchSettings& settings = {},
                                                         SceneDepthView sceneDepth = {},
                                                         cynnl::CpuPrecisionMode precision = cynnl::CpuPrecisionMode::Fp16Emulated) const;

    [[nodiscard]] SurfaceFrameOutput renderSurface(const CameraParams& camera,
                                                   uint32_t width, uint32_t height,
                                                   const RaymarchSettings& settings = {},
                                                   SceneDepthView sceneDepth = {},
                                                   cynnl::CpuPrecisionMode precision = cynnl::CpuPrecisionMode::Fp16Emulated) const;

private:
    struct LightDensity; // built by the first render that needs it, shared by the copies of the session

    NrmAsset asset_{};
    std::shared_ptr<LightDensity> lightDensity_;
};

// Image quality & visualization utilities
struct ImageQualityMetrics {
    double mse = 0.0;
    double psnrDb = 0.0;
    double ssim = 0.0;
};

[[nodiscard]] ImageQualityMetrics computeImageQuality(std::span<const Vec3> refImg,
                                                      std::span<const Vec3> testImg,
                                                      uint32_t width, uint32_t height);

// Tone-mapped (ACES-like filmic + sRGB gamma) binary P6 PPM writer.
[[nodiscard]] Status writePpmRgb(const std::filesystem::path& path,
                                 std::span<const Vec3> rgb,
                                 uint32_t width, uint32_t height,
                                 bool applyTonemap = true);

// Turbo-like false-color heatmap PPM writer for raymarching step counts.
[[nodiscard]] Status writeStepHeatmapPpm(const std::filesystem::path& path,
                                         std::span<const uint32_t> steps,
                                         uint32_t width, uint32_t height,
                                         uint32_t maxScaleSteps = 32);

} // namespace cynrm
