// Copyright (c) 2026 CyNRM Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynnl/vk/buffer.hpp"
#include "cynnl/vk/compute_kernel.hpp"
#include "cynnl/vk/context.hpp"
#include "cynnl/vk/inline_eval.hpp"
#include "cynnl/vk/network.hpp"
#include "cynrm/core/format.hpp"
#include "cynrm/core/raymarch_cpu.hpp"
#include "cynrm/core/types.hpp"
#include "cynrm/vk/shader_source.hpp"

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace cynrm::vk {

// Exact C++ mirror of shaders/public/cynrm.slang :: CynrmRaymarchParams (576 bytes).
struct alignas(16) GpuRaymarchParams {
    cynnl::vk::InlineEvalDesc inlineDesc{};      // 128 bytes [0..127]
    cynnl::vk::InlineInferAddresses inlineAddrs{}; // 88 bytes [128..215]
    uint32_t width = 0;                          // [216]
    uint32_t height = 0;                         // [220]
    uint32_t fullWidth = 0;                      // [224]
    uint32_t fullHeight = 0;                     // [228]
    uint32_t occDimX = 0;                        // [232]
    uint32_t occDimY = 0;                        // [236]
    uint32_t occDimZ = 0;                        // [240]
    uint32_t occMode = 0;                        // [244]
    float occMaxScale = 1.0f;                    // [248]
    uint32_t flags = 0;                          // [252]
    float camOriginNear[4]{};                    // [256]
    float camForwardFar[4]{};                    // [272]
    float camRightTan[4]{};                      // [288]
    float camUpAspect[4]{};                      // [304]
    float aabbMinStyle[4]{};                     // [320]
    float aabbMaxViewDep[4]{};                   // [336]
    float volScaleParams[4]{};                   // [352]
    float volAlbedoPhaseG1[4]{};                 // [368]
    float volSunDirPhaseG2[4]{};                 // [384]
    float volSunColorBlend[4]{};                 // [400]
    float volAmbientSdfScale[4]{};               // [416]
    float surfParams[4]{};                       // [432]
    uint32_t maxSteps = 24;                      // [448]
    uint32_t surfaceMaxSteps = 96;               // [452]
    uint32_t bisectionSteps = 3;                 // [456]
    uint32_t frameIndex = 0;                     // [460]
    float minStepSize = 0.0f;                    // [464]
    float maxStepSize = 0.0f;                    // [468]
    float temporalAlpha = 0.12f;                 // [472]
    float bilateralDepthSigma = 0.15f;           // [476]
    float bgHorizonScale[4]{};                   // [480]
    float bgZenithPad[4]{};                      // [496]
    float prevViewProjCol0[4]{};                 // [512]
    float prevViewProjCol1[4]{};                 // [528]
    float prevViewProjCol2[4]{};                 // [544]
    float prevViewProjCol3[4]{};                 // [560]
};
static_assert(sizeof(GpuRaymarchParams) == 576, "GpuRaymarchParams must match CynrmRaymarchParams (576 bytes)");

struct VkNrmSessionCreateInfo {
    uint32_t maxWidth = 1920;
    uint32_t maxHeight = 1080;
    cynnl::ExecutionBackend inferBackend = cynnl::ExecutionBackend::Auto; // Auto, GpuFp16, GpuDp4a, GpuCoopVec
    uint32_t maxFramesInFlight = 3;
    uint32_t maxRendersPerFrame = 8; // recordVolumetric / recordSurface calls between two beginFrame()
    const IShaderBinarySource* shaderSource = nullptr; // nullptr = embedded SPIR-V
    bool autoUploadFromAsset = true;                   // synchronous upload using queue + cmdPool below
    VkQueue uploadQueue = VK_NULL_HANDLE;
    VkCommandPool uploadCmdPool = VK_NULL_HANDLE;
    // Mode 1: accept RaymarchSettings::dynamicLight. create() then samples the density of the network on
    // the CPU (a few ms) and the session needs the nrm_sun_depth program and 256 KiB of GPU memory.
    bool dynamicLighting = false;
};

// Non-owning Vulkan 1.3/1.4 neural raymarching runtime session.
// Uses CyNNL 0.4.0 cynnlEvalInline via VK_KHR_buffer_device_address (CynnlInlineAddresses).
class VkNrmSession {
public:
    VkNrmSession();
    ~VkNrmSession();

    VkNrmSession(const VkNrmSession&) = delete;
    VkNrmSession& operator=(const VkNrmSession&) = delete;
    VkNrmSession(VkNrmSession&&) noexcept;
    VkNrmSession& operator=(VkNrmSession&&) noexcept;

    static Result<VkNrmSession> create(const cynnl::vk::VkContext& ctx,
                                       const NrmAsset& asset,
                                       const VkNrmSessionCreateInfo& info);

    // Non-blocking frame slot management (Cyngine convention). To call once per frame, when the GPU is
    // done with the previous frame of the same slot. A host that never calls it must not have more than
    // maxFramesInFlight * maxRendersPerFrame renders in flight.
    void beginFrame(uint32_t frameSlot) noexcept;
    // For a camera cut. A change of resolution resets the history by itself.
    void resetTemporalHistory() noexcept;

    // Non-blocking GPU asset upload (when autoUploadFromAsset == false).
    [[nodiscard]] uint64_t uploadStagingBytes() const noexcept;
    Status recordUploadAsset(VkCommandBuffer cmd, const cynnl::vk::StagingRange& staging);

    // Non-blocking command-buffer recording (zero queue waits!).
    // Several renders may be recorded in one frame, each with its own camera and settings (OutOfRange
    // beyond maxRendersPerFrame). They share the output buffers: use or copy the result of one before
    // recording the next. They also share the temporal history: a view that uses a reduced
    // resolutionScale needs a session of its own.
    // Each call starts with a barrier on the work recorded before it on the same queue (compute, transfer
    // and graphics writes, `sceneDepthBuf` included). The host only places the barrier after it.
    // `sceneDepthBuf`: optional full-res [width*height] FP32 linear ray depth buffer for Early-Z.
    // Pass an empty BufferSlice{} for no scene occlusion.
    Status recordVolumetric(VkCommandBuffer cmd,
                            const CameraParams& camera,
                            uint32_t width, uint32_t height,
                            const RaymarchSettings& settings = {},
                            cynnl::vk::BufferSlice sceneDepthBuf = {});

    Status recordSurface(VkCommandBuffer cmd,
                         const CameraParams& camera,
                         uint32_t width, uint32_t height,
                         const RaymarchSettings& settings = {},
                         cynnl::vk::BufferSlice sceneDepthBuf = {});

    // Zero-copy GPU output buffer slices (valid after the recorded pass finishes on GPU).
    [[nodiscard]] cynnl::vk::BufferSlice volumetricRadTransSlice() const noexcept;
    [[nodiscard]] cynnl::vk::BufferSlice volumetricCompositedSlice() const noexcept;
    [[nodiscard]] cynnl::vk::BufferSlice volumetricStepsSlice() const noexcept;
    [[nodiscard]] uint32_t lastWorkWidth() const noexcept;
    [[nodiscard]] uint32_t lastWorkHeight() const noexcept;

    [[nodiscard]] cynnl::vk::BufferSlice surfaceNormalDepthSlice() const noexcept;
    [[nodiscard]] cynnl::vk::BufferSlice surfaceShadedMaskSlice() const noexcept;
    [[nodiscard]] cynnl::vk::BufferSlice surfaceStepsSlice() const noexcept;

    // Synchronous readback convenience helpers (for standalone tests, tools, and benchmarks).
    Result<VolumetricFrameOutput> renderVolumetricSync(VkQueue queue, VkCommandPool cmdPool,
                                                       const CameraParams& camera,
                                                       uint32_t width, uint32_t height,
                                                       const RaymarchSettings& settings = {},
                                                       std::span<const float> sceneDepth = {});

    Result<SurfaceFrameOutput> renderSurfaceSync(VkQueue queue, VkCommandPool cmdPool,
                                                 const CameraParams& camera,
                                                 uint32_t width, uint32_t height,
                                                 const RaymarchSettings& settings = {},
                                                 std::span<const float> sceneDepth = {});

    // Inspection
    [[nodiscard]] cynnl::ExecutionBackend activeInferBackend() const noexcept;
    [[nodiscard]] const NrmAsset& asset() const noexcept;
    [[nodiscard]] const cynnl::vk::VkNetwork& network() const noexcept;
    [[nodiscard]] uint64_t allocatedNetworkDeviceBytes() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace cynrm::vk
