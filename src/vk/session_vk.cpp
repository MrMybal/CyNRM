// Copyright (c) 2026 CyNRM Contributors
// SPDX-License-Identifier: MIT

#include "cynrm/vk/session_vk.hpp"

#include "cynnl/vk/inline_eval.hpp"
#include "cynrm/core/lighting.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>

namespace cynrm::vk {

namespace {

constexpr uint32_t kFlagEmptySpaceSkip = 1u << 0;
constexpr uint32_t kFlagJitter         = 1u << 1;
constexpr uint32_t kFlagOverRelax      = 1u << 2;
constexpr uint32_t kFlagHasSceneDepth  = 1u << 3;
constexpr uint32_t kFlagHasHistory     = 1u << 4;
constexpr uint32_t kFlagDynamicLight   = 1u << 5;

constexpr uint64_t kLightGridBytes = sizeof(float) * kLightGridDim * kLightGridDim * kLightGridDim;

std::span<const uint32_t> resolveSpirv(std::string_view name, const IShaderBinarySource* userSource) {
    if (userSource != nullptr) {
        auto s = userSource->spirv(name);
        if (!s.empty()) {
            return s;
        }
    }
    return embeddedSpirv(name);
}

void fillGpuParams(GpuRaymarchParams& dst,
                   const cynnl::vk::InlineEvalDesc& inlineDesc,
                   const cynnl::vk::InlineInferAddresses& inlineAddrs,
                   const NrmAsset& asset,
                   const CameraParams& camera,
                   uint32_t workW, uint32_t workH,
                   uint32_t fullW, uint32_t fullH,
                   const RaymarchSettings& settings,
                   bool hasSceneDepth,
                   bool hasHistory)
{
    dst = GpuRaymarchParams{};
    dst.inlineDesc = inlineDesc;
    dst.inlineAddrs = inlineAddrs;
    dst.width = workW;
    dst.height = workH;
    dst.fullWidth = fullW;
    dst.fullHeight = fullH;
    dst.occDimX = asset.occupancyGrid.dimX();
    dst.occDimY = asset.occupancyGrid.dimY();
    dst.occDimZ = asset.occupancyGrid.dimZ();
    dst.occMode = static_cast<uint32_t>(asset.occupancyGrid.mode());
    dst.occMaxScale = asset.occupancyGrid.maxValueScale();

    uint32_t flags = 0u;
    if (settings.enableEmptySpaceSkipping) flags |= kFlagEmptySpaceSkip;
    if (settings.enableJitter)             flags |= kFlagJitter;
    if (settings.enableOverRelaxation)     flags |= kFlagOverRelax;
    if (hasSceneDepth)                     flags |= kFlagHasSceneDepth;
    if (hasHistory)                        flags |= kFlagHasHistory;
    if (settings.dynamicLight)             flags |= kFlagDynamicLight;
    dst.flags = flags;

    dst.camOriginNear[0] = camera.origin.x;
    dst.camOriginNear[1] = camera.origin.y;
    dst.camOriginNear[2] = camera.origin.z;
    dst.camOriginNear[3] = camera.nearPlane;

    dst.camForwardFar[0] = camera.forward.x;
    dst.camForwardFar[1] = camera.forward.y;
    dst.camForwardFar[2] = camera.forward.z;
    dst.camForwardFar[3] = camera.farPlane;

    dst.camRightTan[0] = camera.right.x;
    dst.camRightTan[1] = camera.right.y;
    dst.camRightTan[2] = camera.right.z;
    dst.camRightTan[3] = camera.tanHalfFovY;

    dst.camUpAspect[0] = camera.up.x;
    dst.camUpAspect[1] = camera.up.y;
    dst.camUpAspect[2] = camera.up.z;
    dst.camUpAspect[3] = camera.aspect;

    dst.aabbMinStyle[0] = asset.aabb.minBounds.x;
    dst.aabbMinStyle[1] = asset.aabb.minBounds.y;
    dst.aabbMinStyle[2] = asset.aabb.minBounds.z;
    dst.aabbMinStyle[3] = static_cast<float>(asset.volumetric.style);

    dst.aabbMaxViewDep[0] = asset.aabb.maxBounds.x;
    dst.aabbMaxViewDep[1] = asset.aabb.maxBounds.y;
    dst.aabbMaxViewDep[2] = asset.aabb.maxBounds.z;
    dst.aabbMaxViewDep[3] = static_cast<float>(asset.volumetric.viewDependent);

    dst.volScaleParams[0] = asset.volumetric.densityScale;
    dst.volScaleParams[1] = asset.volumetric.radianceScale;
    dst.volScaleParams[2] = asset.volumetric.emissionStrength;
    const VolumetricLight light = settings.dynamicLight.value_or(bakedLight(asset.volumetric));
    const Vec3 sunDir = normalize(light.sunDir);
    dst.volScaleParams[3] = light.powderStrength;

    dst.volAlbedoPhaseG1[0] = asset.volumetric.albedo.x;
    dst.volAlbedoPhaseG1[1] = asset.volumetric.albedo.y;
    dst.volAlbedoPhaseG1[2] = asset.volumetric.albedo.z;
    dst.volAlbedoPhaseG1[3] = asset.volumetric.phaseG1;

    dst.volSunDirPhaseG2[0] = sunDir.x;
    dst.volSunDirPhaseG2[1] = sunDir.y;
    dst.volSunDirPhaseG2[2] = sunDir.z;
    dst.volSunDirPhaseG2[3] = asset.volumetric.phaseG2;

    dst.volSunColorBlend[0] = light.sunColor.x;
    dst.volSunColorBlend[1] = light.sunColor.y;
    dst.volSunColorBlend[2] = light.sunColor.z;
    dst.volSunColorBlend[3] = asset.volumetric.phaseBlend;

    dst.volAmbientSdfScale[0] = light.ambientColor.x;
    dst.volAmbientSdfScale[1] = light.ambientColor.y;
    dst.volAmbientSdfScale[2] = light.ambientColor.z;
    dst.volAmbientSdfScale[3] = asset.surface.sdfScale;

    dst.surfParams[0] = asset.surface.overRelaxOmega;
    dst.surfParams[1] = asset.surface.hitEpsilon;
    dst.surfParams[2] = asset.surface.normalEps;
    dst.surfParams[3] = settings.transmittanceThreshold;

    dst.maxSteps = settings.maxSteps;
    dst.surfaceMaxSteps = asset.surface.maxSteps;
    dst.bisectionSteps = asset.surface.bisectionSteps;
    dst.frameIndex = settings.frameIndex;

    dst.minStepSize = settings.minStepSize;
    dst.maxStepSize = settings.maxStepSize;
    dst.temporalAlpha = settings.temporalBlendAlpha;
    dst.bilateralDepthSigma = settings.bilateralDepthSigma;

    dst.bgHorizonScale[0] = settings.backgroundHorizon.x;
    dst.bgHorizonScale[1] = settings.backgroundHorizon.y;
    dst.bgHorizonScale[2] = settings.backgroundHorizon.z;
    dst.bgHorizonScale[3] = static_cast<float>(static_cast<uint32_t>(settings.resolutionScale));

    dst.bgZenithPad[0] = settings.backgroundColor.x;
    dst.bgZenithPad[1] = settings.backgroundColor.y;
    dst.bgZenithPad[2] = settings.backgroundColor.z;
    dst.bgZenithPad[3] = 0.0f;

    for (int i = 0; i < 4; ++i) {
        dst.prevViewProjCol0[i] = camera.prevViewProj.m[0 + i];
        dst.prevViewProjCol1[i] = camera.prevViewProj.m[4 + i];
        dst.prevViewProjCol2[i] = camera.prevViewProj.m[8 + i];
        dst.prevViewProjCol3[i] = camera.prevViewProj.m[12 + i];
    }
}

} // namespace

struct VkNrmSession::Impl {
    cynnl::vk::VkContext ctx;
    NrmAsset asset;
    cynnl::vk::VkNetwork network;
    cynnl::ExecutionBackend activeBackend = cynnl::ExecutionBackend::GpuFp16;
    cynnl::vk::InlineEvalDesc inlineDesc{};
    cynnl::vk::InlineInferAddresses inlineAddrs{};

    uint32_t maxWidth = 0;
    uint32_t maxHeight = 0;
    uint32_t maxFramesInFlight = 3;
    uint32_t maxRendersPerFrame = 1;
    uint32_t currentFrameSlot = 0;
    uint32_t rendersInFrame = 0;   // since beginFrame(), or since the creation of the session
    bool explicitFrames = false;   // beginFrame() was called
    uint64_t paramsStride = 0;

    cynnl::vk::DescriptorArena arena;
    cynnl::vk::ComputeKernel raymarchKernel;
    cynnl::vk::ComputeKernel temporalKernel;
    cynnl::vk::ComputeKernel sunDepthKernel; // only with VkNrmSessionCreateInfo::dynamicLighting

    // GPU buffers
    cynnl::vk::GpuBuffer paramsBuf;         // HOST_VISIBLE, one per render: maxFramesInFlight * maxRendersPerFrame
    cynnl::vk::GpuBuffer occGridBuf;        // DEVICE_LOCAL, skip distances of the grid, padded to 4 bytes
    cynnl::vk::GpuBuffer dummyDepthBuf;     // DEVICE_LOCAL, 4 bytes
    cynnl::vk::GpuBuffer lightDensityBuf;   // DEVICE_LOCAL, buildLightDensity()
    cynnl::vk::GpuBuffer sunDepthBuf;       // DEVICE_LOCAL, written by sunDepthKernel
    cynnl::vk::GpuBuffer workRadTransBuf;   // float4[maxW * maxH]
    cynnl::vk::GpuBuffer workCompDepthBuf;  // float4[maxW * maxH]
    cynnl::vk::GpuBuffer workStepsBuf;      // uint32[maxW * maxH]

    // Ping-pong full-resolution history & output for temporal upsampling (Mode 1)
    cynnl::vk::GpuBuffer historyRadTrans[2];
    cynnl::vk::GpuBuffer fullCompositedBuf;
    uint32_t historyIdx = 0;
    bool hasHistory = false;
    uint32_t historyWidth = 0;
    uint32_t historyHeight = 0;
    bool lastUsedTemporalUpsample = false;
    uint32_t lastWorkW = 0;
    uint32_t lastWorkH = 0;

    LightGrid lightDensity; // empty without dynamicLighting

    uint64_t occGridAlignedBytes = 0;
    uint64_t netUploadStagingBytes = 0;

    // Writes the parameters of one render where no render in flight reads them. Returns their offset.
    Result<uint64_t> writeParams(const GpuRaymarchParams& params) {
        if (explicitFrames && rendersInFrame >= maxRendersPerFrame) {
            return Status::error(StatusCode::OutOfRange,
                "VkNrmSession: more than maxRendersPerFrame renders since beginFrame()");
        }
        const uint32_t slot = (currentFrameSlot * maxRendersPerFrame + rendersInFrame) %
                              (maxFramesInFlight * maxRendersPerFrame);
        const uint64_t offset = slot * paramsStride;
        if (auto st = paramsBuf.uploadHost(&params, sizeof(GpuRaymarchParams), offset); !st.ok()) {
            return st;
        }
        ++rendersInFrame;
        return offset;
    }

    // Staging bytes of everything but the network: skip distances, then the light density.
    [[nodiscard]] uint64_t gridStagingBytes() const noexcept {
        return occGridAlignedBytes + (lightDensity.empty() ? 0ull : kLightGridBytes);
    }
    void writeGridStaging(uint8_t* dst) const {
        std::memset(dst, 0, static_cast<size_t>(occGridAlignedBytes));
        std::memcpy(dst, asset.occupancyGrid.skipDistances().data(), asset.occupancyGrid.byteSize());
        if (!lightDensity.empty()) {
            std::memcpy(dst + occGridAlignedBytes, lightDensity.data(), static_cast<size_t>(kLightGridBytes));
        }
    }
    void recordGridUpload(VkCommandBuffer cmd, VkBuffer staging, uint64_t offset) const {
        const VkBufferCopy occ{offset, 0, occGridAlignedBytes};
        ctx.table().vkCmdCopyBuffer(cmd, staging, occGridBuf.handle(), 1, &occ);
        if (!lightDensity.empty()) {
            const VkBufferCopy density{offset + occGridAlignedBytes, 0, kLightGridBytes};
            ctx.table().vkCmdCopyBuffer(cmd, staging, lightDensityBuf.handle(), 1, &density);
        }
        ctx.table().vkCmdFillBuffer(cmd, dummyDepthBuf.handle(), 0, 16, 0x47C35000u); // 100000.0f
        ctx.barrierTransferToCompute(cmd);
    }
};

VkNrmSession::VkNrmSession() = default;
VkNrmSession::~VkNrmSession() = default;
VkNrmSession::VkNrmSession(VkNrmSession&&) noexcept = default;
VkNrmSession& VkNrmSession::operator=(VkNrmSession&&) noexcept = default;

Result<VkNrmSession> VkNrmSession::create(const cynnl::vk::VkContext& ctx,
                                          const NrmAsset& asset,
                                          const VkNrmSessionCreateInfo& info)
{
    if (!ctx.valid()) {
        return Status::error(StatusCode::InvalidArgument, "VkNrmSession::create: invalid VkContext");
    }
    if (!asset.valid()) {
        return Status::error(StatusCode::InvalidArgument, 
                             std::string("VkNrmSession::create: invalid NrmAsset: ") + asset.invalidReason());
    }
    if (info.maxWidth == 0 || info.maxHeight == 0) {
        return Status::error(StatusCode::InvalidArgument, "VkNrmSession::create: invalid maxWidth/maxHeight");
    }

    const auto& caps = ctx.capabilities();
    if (!caps.supportsBufferDeviceAddress || !caps.supportsInt64) {
        return Status::error(StatusCode::Unsupported,
            "VkNrmSession requires VK_KHR_buffer_device_address and shaderInt64 for cynnlEvalInline BDA");
    }

    const auto compat = cynnl::vk::queryInlineCompatibility(asset.network->config(), caps);
    cynnl::ExecutionBackend chosenBackend = cynnl::ExecutionBackend::GpuFp16;
    if (info.inferBackend == cynnl::ExecutionBackend::Auto) {
        if (compat.coopVec.supported && !resolveSpirv(
                asset.mode == NrmMode::Volumetric ? "nrm_volumetric_coopvec" : "nrm_surface_coopvec",
                info.shaderSource).empty()) {
            chosenBackend = cynnl::ExecutionBackend::GpuCoopVec;
        } else if (compat.fp16.supported) {
            chosenBackend = cynnl::ExecutionBackend::GpuFp16;
        } else {
            return Status::error(StatusCode::Unsupported, "No supported CyNNL inline backend on this device");
        }
    } else if (info.inferBackend == cynnl::ExecutionBackend::GpuCoopVec) {
        if (!compat.coopVec.supported) {
            return Status::error(StatusCode::Unsupported, "CoopVec inline backend unsupported: " + compat.coopVec.reason);
        }
        chosenBackend = cynnl::ExecutionBackend::GpuCoopVec;
    } else if (info.inferBackend == cynnl::ExecutionBackend::GpuDp4a) {
        if (!compat.dp4a.supported) {
            return Status::error(StatusCode::Unsupported, "DP4a inline backend unsupported: " + compat.dp4a.reason);
        }
        chosenBackend = cynnl::ExecutionBackend::GpuDp4a;
    } else if (info.inferBackend == cynnl::ExecutionBackend::GpuFp16) {
        if (!compat.fp16.supported) {
            return Status::error(StatusCode::Unsupported, "FP16 inline backend unsupported: " + compat.fp16.reason);
        }
        chosenBackend = cynnl::ExecutionBackend::GpuFp16;
    } else {
        return Status::error(StatusCode::InvalidArgument, "Unsupported ExecutionBackend for VkNrmSession");
    }

    auto impl = std::make_unique<Impl>();
    impl->ctx = ctx;
    impl->asset = asset;
    impl->maxWidth = info.maxWidth;
    impl->maxHeight = info.maxHeight;
    impl->maxFramesInFlight = std::max(info.maxFramesInFlight, 1u);
    impl->maxRendersPerFrame = std::max(info.maxRendersPerFrame, 1u);
    impl->activeBackend = chosenBackend;

    // 1. Create CyNNL 0.4.0 VkNetwork with BDA buffers enabled!
    cynnl::vk::VkNetworkCreateInfo netCi{};
    netCi.config = asset.network->config();
    netCi.maxBatchSize = 1024;
    netCi.inferBackend = chosenBackend;
    netCi.trainBackend = cynnl::ExecutionBackend::GpuFp16;
    netCi.enableTraining = false;
    netCi.maxFramesInFlight = impl->maxFramesInFlight;
    netCi.deviceAddressBuffers = true; // Enables CynnlInlineAddresses (BDA)!

    auto netRes = cynnl::vk::VkNetwork::create(ctx, netCi);
    if (!netRes.ok()) {
        return netRes.status();
    }
    impl->network = std::move(netRes.value());

    const bool useEma = asset.network->config().ema.enabled;
    auto descRes = cynnl::vk::makeInlineEvalDesc(impl->network, useEma);
    if (!descRes.ok()) {
        return descRes.status();
    }
    auto addrRes = cynnl::vk::inlineInferAddresses(impl->network, useEma);
    if (!addrRes.ok()) {
        return addrRes.status();
    }
    impl->inlineDesc = descRes.value();
    impl->inlineAddrs = addrRes.value();

    // 2. Create compute pipelines from SPIR-V (embedded or external SpirvLibrary)
    const char* mainProgName = nullptr;
    const char* mainEntry = nullptr;
    if (asset.mode == NrmMode::Volumetric) {
        mainEntry = "mainVolumetric";
        if (chosenBackend == cynnl::ExecutionBackend::GpuCoopVec) mainProgName = "nrm_volumetric_coopvec";
        else if (chosenBackend == cynnl::ExecutionBackend::GpuDp4a) mainProgName = "nrm_volumetric_dp4a";
        else mainProgName = "nrm_volumetric_fp16";
    } else {
        mainEntry = "mainSurface";
        if (chosenBackend == cynnl::ExecutionBackend::GpuCoopVec) mainProgName = "nrm_surface_coopvec";
        else if (chosenBackend == cynnl::ExecutionBackend::GpuDp4a) mainProgName = "nrm_surface_dp4a";
        else mainProgName = "nrm_surface_fp16";
    }

    auto mainSpv = resolveSpirv(mainProgName, info.shaderSource);
    if (mainSpv.empty()) {
        return Status::error(StatusCode::InvalidArgument,
            std::string("Missing SPIR-V for ") + mainProgName + " (load via SpirvLibrary when CYNRM_EMBED_SPIRV=OFF)");
    }

    const std::array<uint32_t, 4> specConsts = {
        impl->inlineDesc.hiddenWidth,
        impl->inlineDesc.outputDim,
        impl->inlineDesc.paddedEncodedDim,
        impl->inlineDesc.coopVecOptimalLayout
    };
    cynnl::vk::ComputeKernelDesc kDesc{};
    kDesc.spirv = mainSpv;
    kDesc.entryPoint = mainEntry;
    kDesc.storageBufferCount = asset.mode == NrmMode::Volumetric ? 7u : 6u;
    kDesc.pushConstantBytes = 0u;
    kDesc.specializationConstants = specConsts;
    auto kRes = cynnl::vk::ComputeKernel::create(ctx, kDesc);
    if (!kRes.ok()) {
        return kRes.status();
    }
    impl->raymarchKernel = std::move(kRes.value());

    if (asset.mode == NrmMode::Volumetric) {
        auto tempSpv = resolveSpirv("nrm_temporal_upsample", info.shaderSource);
        if (tempSpv.empty()) {
            return Status::error(StatusCode::InvalidArgument, "Missing SPIR-V for nrm_temporal_upsample");
        }
        cynnl::vk::ComputeKernelDesc tkDesc{};
        tkDesc.spirv = tempSpv;
        tkDesc.entryPoint = "mainTemporalUpsample";
        tkDesc.storageBufferCount = 7u;
        tkDesc.pushConstantBytes = 0u;
        auto tkRes = cynnl::vk::ComputeKernel::create(ctx, tkDesc);
        if (!tkRes.ok()) {
            return tkRes.status();
        }
        impl->temporalKernel = std::move(tkRes.value());
    }

    if (info.dynamicLighting) {
        if (asset.mode != NrmMode::Volumetric) {
            return Status::error(StatusCode::InvalidArgument, "dynamicLighting is for volumetric assets only");
        }
        auto sunSpv = resolveSpirv("nrm_sun_depth", info.shaderSource);
        if (sunSpv.empty()) {
            return Status::error(StatusCode::InvalidArgument, "Missing SPIR-V for nrm_sun_depth");
        }
        cynnl::vk::ComputeKernelDesc skDesc{};
        skDesc.spirv = sunSpv;
        skDesc.entryPoint = "mainSunDepth";
        skDesc.storageBufferCount = 3u;
        auto skRes = cynnl::vk::ComputeKernel::create(ctx, skDesc);
        if (!skRes.ok()) {
            return skRes.status();
        }
        impl->sunDepthKernel = std::move(skRes.value());

        auto density = buildLightDensity(asset);
        if (!density.ok()) {
            return density.status();
        }
        impl->lightDensity = std::move(density.value());
        for (auto* buf : {&impl->lightDensityBuf, &impl->sunDepthBuf}) {
            auto bufRes = cynnl::vk::GpuBuffer::create(
                ctx, kLightGridBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            if (!bufRes.ok()) return bufRes.status();
            *buf = std::move(bufRes.value());
        }
    }

    // 3. DescriptorArena (for GPUs without push descriptors, harmless otherwise)
    cynnl::vk::DescriptorArenaDesc arenaDesc{};
    arenaDesc.frameSlots = impl->maxFramesInFlight;
    arenaDesc.setsPerPool = 64;
    arenaDesc.maxBuffersPerSet = 8;
    auto arenaRes = cynnl::vk::DescriptorArena::create(ctx, arenaDesc);
    if (!arenaRes.ok()) {
        return arenaRes.status();
    }
    impl->arena = std::move(arenaRes.value());

    // 4. Allocate GPU buffers
    const uint64_t minAlign = std::max<uint64_t>(ctx.limits().minStorageBufferOffsetAlignment, 256ull);
    impl->paramsStride = cynnl::alignUp64(sizeof(GpuRaymarchParams), minAlign);

    auto paramsBufRes = cynnl::vk::GpuBuffer::create(
        ctx, impl->paramsStride * impl->maxFramesInFlight * impl->maxRendersPerFrame,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!paramsBufRes.ok()) return paramsBufRes.status();
    impl->paramsBuf = std::move(paramsBufRes.value());

    impl->occGridAlignedBytes = cynnl::alignUp64(std::max<uint64_t>(asset.occupancyGrid.byteSize(), 4ull), 4ull);
    auto occBufRes = cynnl::vk::GpuBuffer::create(
        ctx, impl->occGridAlignedBytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (!occBufRes.ok()) return occBufRes.status();
    impl->occGridBuf = std::move(occBufRes.value());

    auto dummyBufRes = cynnl::vk::GpuBuffer::create(
        ctx, 16u,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (!dummyBufRes.ok()) return dummyBufRes.status();
    impl->dummyDepthBuf = std::move(dummyBufRes.value());

    const uint64_t maxPixels = static_cast<uint64_t>(info.maxWidth) * info.maxHeight;
    const VkBufferUsageFlags outUsage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                        VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                        VK_BUFFER_USAGE_TRANSFER_DST_BIT;

    auto mkOutBuf = [&](uint64_t bytes) -> Result<cynnl::vk::GpuBuffer> {
        return cynnl::vk::GpuBuffer::create(ctx, std::max<uint64_t>(bytes, 16ull),
                                            outUsage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    };

    auto r0 = mkOutBuf(maxPixels * 16ull); if (!r0.ok()) return r0.status();
    impl->workRadTransBuf = std::move(r0.value());
    auto r1 = mkOutBuf(maxPixels * 16ull); if (!r1.ok()) return r1.status();
    impl->workCompDepthBuf = std::move(r1.value());
    auto r2 = mkOutBuf(maxPixels * 4ull);  if (!r2.ok()) return r2.status();
    impl->workStepsBuf = std::move(r2.value());

    if (asset.mode == NrmMode::Volumetric) {
        auto h0 = mkOutBuf(maxPixels * 16ull); if (!h0.ok()) return h0.status();
        auto h1 = mkOutBuf(maxPixels * 16ull); if (!h1.ok()) return h1.status();
        auto fc = mkOutBuf(maxPixels * 16ull); if (!fc.ok()) return fc.status();
        impl->historyRadTrans[0] = std::move(h0.value());
        impl->historyRadTrans[1] = std::move(h1.value());
        impl->fullCompositedBuf = std::move(fc.value());
    }

    impl->netUploadStagingBytes = cynnl::alignUp64(impl->network.uploadStagingBytes(), 256ull);

    VkNrmSession session;
    session.impl_ = std::move(impl);

    // 5. Optional synchronous upload using caller-supplied queue & command pool
    if (info.autoUploadFromAsset) {
        if (info.uploadQueue == VK_NULL_HANDLE || info.uploadCmdPool == VK_NULL_HANDLE) {
            return Status::error(StatusCode::InvalidArgument,
                "autoUploadFromAsset=true requires valid uploadQueue and uploadCmdPool");
        }
        auto upNet = session.impl_->network.uploadFromCpu(info.uploadQueue, info.uploadCmdPool, *asset.network);
        if (!upNet.ok()) {
            return upNet;
        }
        const uint64_t gridBytes = session.impl_->gridStagingBytes();
        std::vector<uint8_t> grids(static_cast<size_t>(gridBytes));
        session.impl_->writeGridStaging(grids.data());

        auto stgRes = cynnl::vk::GpuBuffer::create(
            ctx, gridBytes,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (!stgRes.ok()) return stgRes.status();
        auto stg = std::move(stgRes.value());
        if (auto st = stg.uploadHost(grids.data(), grids.size()); !st.ok()) return st;

        auto subSt = cynnl::vk::submitOneShot(ctx, info.uploadQueue, info.uploadCmdPool, [&](VkCommandBuffer cmd) {
            session.impl_->recordGridUpload(cmd, stg.handle(), 0ull);
        });
        if (!subSt.ok()) return subSt;
    }

    return session;
}

void VkNrmSession::beginFrame(uint32_t frameSlot) noexcept {
    if (!impl_) return;
    impl_->currentFrameSlot = frameSlot % impl_->maxFramesInFlight;
    impl_->rendersInFrame = 0u;
    impl_->explicitFrames = true;
    impl_->arena.beginFrame(impl_->currentFrameSlot);
    impl_->network.beginFrame(impl_->currentFrameSlot);
}

void VkNrmSession::resetTemporalHistory() noexcept {
    if (!impl_) return;
    impl_->hasHistory = false;
    impl_->historyIdx = 0;
}

uint64_t VkNrmSession::uploadStagingBytes() const noexcept {
    if (!impl_) return 0;
    return impl_->netUploadStagingBytes + impl_->gridStagingBytes();
}

Status VkNrmSession::recordUploadAsset(VkCommandBuffer cmd, const cynnl::vk::StagingRange& staging) {
    if (!impl_) return Status::error(StatusCode::InvalidArgument, "Invalid VkNrmSession");
    if (staging.buffer.size < uploadStagingBytes() || staging.mapped == nullptr) {
        return Status::error(StatusCode::InvalidArgument, "StagingRange too small or unmapped");
    }

    cynnl::vk::StagingRange netRange{};
    netRange.buffer = {staging.buffer.buffer, staging.buffer.offset, impl_->netUploadStagingBytes, 0};
    netRange.mapped = staging.mapped;
    if (auto st = impl_->network.recordUploadFromCpu(cmd, *impl_->asset.network, netRange); !st.ok()) {
        return st;
    }

    impl_->writeGridStaging(static_cast<uint8_t*>(staging.mapped) + impl_->netUploadStagingBytes);
    impl_->recordGridUpload(cmd, staging.buffer.buffer, staging.buffer.offset + impl_->netUploadStagingBytes);
    return Status::success();
}

Status VkNrmSession::recordVolumetric(VkCommandBuffer cmd,
                                      const CameraParams& camera,
                                      uint32_t width, uint32_t height,
                                      const RaymarchSettings& settings,
                                      cynnl::vk::BufferSlice sceneDepthBuf)
{
    if (!impl_ || impl_->asset.mode != NrmMode::Volumetric) {
        return Status::error(StatusCode::InvalidArgument, "Session is not configured for Mode 1 Volumetric");
    }
    if (width == 0 || height == 0 || width > impl_->maxWidth || height > impl_->maxHeight) {
        return Status::error(StatusCode::OutOfRange, "Requested resolution exceeds session maxWidth/maxHeight");
    }

    if (settings.dynamicLight && impl_->lightDensity.empty()) {
        return Status::error(StatusCode::InvalidArgument,
            "RaymarchSettings::dynamicLight needs a session created with VkNrmSessionCreateInfo::dynamicLighting");
    }

    const uint32_t scale = std::max<uint32_t>(static_cast<uint32_t>(settings.resolutionScale), 1u);
    const uint32_t workW = (width + scale - 1u) / scale;
    const uint32_t workH = (height + scale - 1u) / scale;
    const bool hasDepth = sceneDepthBuf.valid();
    const bool runTemporal = (scale > 1u);
    // The history is an image of the full resolution: it cannot be read at another one.
    const bool hasHistory = impl_->hasHistory && impl_->historyWidth == width && impl_->historyHeight == height;

    GpuRaymarchParams params{};
    fillGpuParams(params, impl_->inlineDesc, impl_->inlineAddrs, impl_->asset, camera,
                  workW, workH, width, height, settings, hasDepth, hasHistory);

    const auto offset = impl_->writeParams(params);
    if (!offset.ok()) {
        return offset.status();
    }
    const uint64_t pOff = offset.value();

    // The work buffers, the history and the sun depth belong to the session: wait for the renders and the
    // copies recorded before this one, in this command buffer or in the previous frames of the queue.
    impl_->ctx.barrierAllComputeTransfer(cmd);
    impl_->ctx.barrierHostToCompute(cmd);

    if (settings.dynamicLight) {
        const std::array<cynnl::vk::BufferSlice, 3> sBufs = {
            impl_->paramsBuf.slice(pOff, sizeof(GpuRaymarchParams)),
            impl_->lightDensityBuf.slice(0, kLightGridBytes),
            impl_->sunDepthBuf.slice(0, kLightGridBytes)
        };
        if (auto st = impl_->sunDepthKernel.bind(cmd, sBufs, nullptr, 0, &impl_->arena); !st.ok()) {
            return st;
        }
        constexpr uint32_t kGroups = kLightGridDim / 4u;
        impl_->sunDepthKernel.dispatch(cmd, kGroups, kGroups, kGroups);
        impl_->ctx.barrierComputeToCompute(cmd);
    }

    const cynnl::vk::BufferSlice depthSlice = hasDepth ? sceneDepthBuf : impl_->dummyDepthBuf.slice(0, 16);
    const std::array<cynnl::vk::BufferSlice, 7> bufs = {
        impl_->paramsBuf.slice(pOff, sizeof(GpuRaymarchParams)),
        impl_->occGridBuf.slice(0, impl_->occGridAlignedBytes),
        depthSlice,
        impl_->workRadTransBuf.slice(0, static_cast<uint64_t>(workW) * workH * 16ull),
        impl_->workCompDepthBuf.slice(0, static_cast<uint64_t>(workW) * workH * 16ull),
        impl_->workStepsBuf.slice(0, static_cast<uint64_t>(workW) * workH * 4ull),
        settings.dynamicLight ? impl_->sunDepthBuf.slice(0, kLightGridBytes) : impl_->dummyDepthBuf.slice(0, 16)
    };

    if (auto st = impl_->raymarchKernel.bind(cmd, bufs, nullptr, 0, &impl_->arena); !st.ok()) {
        return st;
    }
    impl_->raymarchKernel.dispatch(cmd, (workW + 7u) / 8u, (workH + 7u) / 8u, 1u);

    impl_->lastWorkW = workW;
    impl_->lastWorkH = workH;

    if (runTemporal) {
        impl_->ctx.barrierComputeToCompute(cmd);
        const uint32_t prevIdx = impl_->historyIdx;
        const uint32_t nextIdx = 1u - prevIdx;
        const uint64_t fullBytes = static_cast<uint64_t>(width) * height * 16ull;

        const std::array<cynnl::vk::BufferSlice, 7> tBufs = {
            impl_->paramsBuf.slice(pOff, sizeof(GpuRaymarchParams)),
            impl_->workRadTransBuf.slice(0, static_cast<uint64_t>(workW) * workH * 16ull),
            impl_->workCompDepthBuf.slice(0, static_cast<uint64_t>(workW) * workH * 16ull),
            depthSlice,
            impl_->historyRadTrans[prevIdx].slice(0, fullBytes),
            impl_->historyRadTrans[nextIdx].slice(0, fullBytes),
            impl_->fullCompositedBuf.slice(0, fullBytes)
        };
        if (auto st = impl_->temporalKernel.bind(cmd, tBufs, nullptr, 0, &impl_->arena); !st.ok()) {
            return st;
        }
        impl_->temporalKernel.dispatch(cmd, (width + 7u) / 8u, (height + 7u) / 8u, 1u);

        impl_->historyIdx = nextIdx;
        impl_->hasHistory = true;
        impl_->historyWidth = width;
        impl_->historyHeight = height;
        impl_->lastUsedTemporalUpsample = true;
    } else {
        impl_->lastUsedTemporalUpsample = false;
    }

    return Status::success();
}

Status VkNrmSession::recordSurface(VkCommandBuffer cmd,
                                   const CameraParams& camera,
                                   uint32_t width, uint32_t height,
                                   const RaymarchSettings& settings,
                                   cynnl::vk::BufferSlice sceneDepthBuf)
{
    if (!impl_ || impl_->asset.mode != NrmMode::Surface) {
        return Status::error(StatusCode::InvalidArgument, "Session is not configured for Mode 2 Surface");
    }
    if (width == 0 || height == 0 || width > impl_->maxWidth || height > impl_->maxHeight) {
        return Status::error(StatusCode::OutOfRange, "Requested resolution exceeds session maxWidth/maxHeight");
    }

    const bool hasDepth = sceneDepthBuf.valid();
    GpuRaymarchParams params{};
    fillGpuParams(params, impl_->inlineDesc, impl_->inlineAddrs, impl_->asset, camera,
                  width, height, width, height, settings, hasDepth, false);

    const auto offset = impl_->writeParams(params);
    if (!offset.ok()) {
        return offset.status();
    }
    const uint64_t pOff = offset.value();

    // The work buffers, the history and the sun depth belong to the session: wait for the renders and the
    // copies recorded before this one, in this command buffer or in the previous frames of the queue.
    impl_->ctx.barrierAllComputeTransfer(cmd);
    impl_->ctx.barrierHostToCompute(cmd);

    const cynnl::vk::BufferSlice depthSlice = hasDepth ? sceneDepthBuf : impl_->dummyDepthBuf.slice(0, 16);
    const uint64_t pixels = static_cast<uint64_t>(width) * height;
    const std::array<cynnl::vk::BufferSlice, 6> bufs = {
        impl_->paramsBuf.slice(pOff, sizeof(GpuRaymarchParams)),
        impl_->occGridBuf.slice(0, impl_->occGridAlignedBytes),
        depthSlice,
        impl_->workRadTransBuf.slice(0, pixels * 16ull),   // normalDepth
        impl_->workCompDepthBuf.slice(0, pixels * 16ull),  // shadedMask
        impl_->workStepsBuf.slice(0, pixels * 4ull)
    };

    if (auto st = impl_->raymarchKernel.bind(cmd, bufs, nullptr, 0, &impl_->arena); !st.ok()) {
        return st;
    }
    impl_->raymarchKernel.dispatch(cmd, (width + 7u) / 8u, (height + 7u) / 8u, 1u);
    impl_->lastWorkW = width;
    impl_->lastWorkH = height;
    return Status::success();
}

cynnl::vk::BufferSlice VkNrmSession::volumetricRadTransSlice() const noexcept {
    if (!impl_) return {};
    return impl_->lastUsedTemporalUpsample
        ? impl_->historyRadTrans[impl_->historyIdx].slice()
        : impl_->workRadTransBuf.slice();
}

cynnl::vk::BufferSlice VkNrmSession::volumetricCompositedSlice() const noexcept {
    if (!impl_) return {};
    return impl_->lastUsedTemporalUpsample
        ? impl_->fullCompositedBuf.slice()
        : impl_->workCompDepthBuf.slice();
}

cynnl::vk::BufferSlice VkNrmSession::volumetricStepsSlice() const noexcept {
    return impl_ ? impl_->workStepsBuf.slice() : cynnl::vk::BufferSlice{};
}

uint32_t VkNrmSession::lastWorkWidth() const noexcept { return impl_ ? impl_->lastWorkW : 0u; }
uint32_t VkNrmSession::lastWorkHeight() const noexcept { return impl_ ? impl_->lastWorkH : 0u; }

cynnl::vk::BufferSlice VkNrmSession::surfaceNormalDepthSlice() const noexcept {
    return impl_ ? impl_->workRadTransBuf.slice() : cynnl::vk::BufferSlice{};
}

cynnl::vk::BufferSlice VkNrmSession::surfaceShadedMaskSlice() const noexcept {
    return impl_ ? impl_->workCompDepthBuf.slice() : cynnl::vk::BufferSlice{};
}

cynnl::vk::BufferSlice VkNrmSession::surfaceStepsSlice() const noexcept {
    return impl_ ? impl_->workStepsBuf.slice() : cynnl::vk::BufferSlice{};
}

Result<VolumetricFrameOutput> VkNrmSession::renderVolumetricSync(VkQueue queue, VkCommandPool cmdPool,
                                                                 const CameraParams& camera,
                                                                 uint32_t width, uint32_t height,
                                                                 const RaymarchSettings& settings,
                                                                 std::span<const float> sceneDepth)
{
    if (!impl_) return Status::error(StatusCode::InvalidArgument, "Invalid VkNrmSession");
    const uint32_t rendersBefore = impl_->rendersInFrame;
    const uint64_t fullPixels = static_cast<uint64_t>(width) * height;
    const uint32_t scale = std::max<uint32_t>(static_cast<uint32_t>(settings.resolutionScale), 1u);
    const uint32_t workW = (width + scale - 1u) / scale;
    const uint32_t workH = (height + scale - 1u) / scale;
    const uint64_t workPixels = static_cast<uint64_t>(workW) * workH;

    cynnl::vk::GpuBuffer depthBuf;
    if (!sceneDepth.empty()) {
        if (sceneDepth.size() < fullPixels) {
            return Status::error(StatusCode::InvalidArgument, "sceneDepth smaller than width*height");
        }
        auto dRes = cynnl::vk::GpuBuffer::create(
            impl_->ctx, fullPixels * 4ull,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (!dRes.ok()) return dRes.status();
        depthBuf = std::move(dRes.value());
        if (auto st = depthBuf.uploadHost(sceneDepth.data(), fullPixels * 4ull); !st.ok()) return st;
    }

    auto rbRT = cynnl::vk::GpuBuffer::create(
        impl_->ctx, fullPixels * 16ull, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!rbRT.ok()) return rbRT.status();
    auto rbComp = cynnl::vk::GpuBuffer::create(
        impl_->ctx, fullPixels * 16ull, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!rbComp.ok()) return rbComp.status();
    auto rbSteps = cynnl::vk::GpuBuffer::create(
        impl_->ctx, workPixels * 4ull, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!rbSteps.ok()) return rbSteps.status();

    Status recStatus = Status::success();
    auto subSt = cynnl::vk::submitOneShot(impl_->ctx, queue, cmdPool, [&](VkCommandBuffer cmd) {
        recStatus = recordVolumetric(cmd, camera, width, height, settings,
                                     depthBuf.valid() ? depthBuf.slice() : cynnl::vk::BufferSlice{});
        if (!recStatus.ok()) return;
        impl_->ctx.barrierComputeToTransfer(cmd);
        VkBufferCopy cpRT{0, 0, fullPixels * 16ull};
        VkBufferCopy cpSteps{0, 0, workPixels * 4ull};
        impl_->ctx.table().vkCmdCopyBuffer(cmd, volumetricRadTransSlice().buffer, rbRT.value().handle(), 1, &cpRT);
        impl_->ctx.table().vkCmdCopyBuffer(cmd, volumetricCompositedSlice().buffer, rbComp.value().handle(), 1, &cpRT);
        impl_->ctx.table().vkCmdCopyBuffer(cmd, volumetricStepsSlice().buffer, rbSteps.value().handle(), 1, &cpSteps);
        impl_->ctx.barrierToHost(cmd);
    });
    if (!subSt.ok()) return subSt;
    if (!recStatus.ok()) return recStatus;
    impl_->rendersInFrame = rendersBefore; // done on the GPU: its parameters are free again

    VolumetricFrameOutput out;
    out.width = width;
    out.height = height;
    out.radianceTransmittance.resize(static_cast<size_t>(fullPixels));
    out.compositedRgb.resize(static_cast<size_t>(fullPixels));
    out.stepCounts.resize(static_cast<size_t>(fullPixels), 0u);

    std::vector<Vec4> compTmp(static_cast<size_t>(fullPixels));
    std::vector<uint32_t> workSteps(static_cast<size_t>(workPixels));
    if (auto st = rbRT.value().downloadHost(out.radianceTransmittance.data(), fullPixels * 16ull); !st.ok()) return st;
    if (auto st = rbComp.value().downloadHost(compTmp.data(), fullPixels * 16ull); !st.ok()) return st;
    if (auto st = rbSteps.value().downloadHost(workSteps.data(), workPixels * 4ull); !st.ok()) return st;

    for (size_t i = 0; i < static_cast<size_t>(fullPixels); ++i) {
        out.compositedRgb[i] = {compTmp[i].x, compTmp[i].y, compTmp[i].z};
    }

    uint64_t totalSteps = 0;
    for (uint32_t y = 0; y < height; ++y) {
        const uint32_t wy = std::min(y / scale, workH - 1u);
        for (uint32_t x = 0; x < width; ++x) {
            const uint32_t wx = std::min(x / scale, workW - 1u);
            out.stepCounts[y * width + x] = workSteps[wy * workW + wx];
        }
    }
    for (uint32_t s : workSteps) totalSteps += s;
    out.avgStepsPerPixel = fullPixels > 0 ? static_cast<double>(totalSteps) / static_cast<double>(fullPixels) : 0.0;
    return out;
}

Result<SurfaceFrameOutput> VkNrmSession::renderSurfaceSync(VkQueue queue, VkCommandPool cmdPool,
                                                           const CameraParams& camera,
                                                           uint32_t width, uint32_t height,
                                                           const RaymarchSettings& settings,
                                                           std::span<const float> sceneDepth)
{
    if (!impl_) return Status::error(StatusCode::InvalidArgument, "Invalid VkNrmSession");
    const uint32_t rendersBefore = impl_->rendersInFrame;
    const uint64_t pixels = static_cast<uint64_t>(width) * height;

    cynnl::vk::GpuBuffer depthBuf;
    if (!sceneDepth.empty()) {
        if (sceneDepth.size() < pixels) {
            return Status::error(StatusCode::InvalidArgument, "sceneDepth smaller than width*height");
        }
        auto dRes = cynnl::vk::GpuBuffer::create(
            impl_->ctx, pixels * 4ull,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (!dRes.ok()) return dRes.status();
        depthBuf = std::move(dRes.value());
        if (auto st = depthBuf.uploadHost(sceneDepth.data(), pixels * 4ull); !st.ok()) return st;
    }

    auto rbND = cynnl::vk::GpuBuffer::create(
        impl_->ctx, pixels * 16ull, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!rbND.ok()) return rbND.status();
    auto rbSM = cynnl::vk::GpuBuffer::create(
        impl_->ctx, pixels * 16ull, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!rbSM.ok()) return rbSM.status();
    auto rbSteps = cynnl::vk::GpuBuffer::create(
        impl_->ctx, pixels * 4ull, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!rbSteps.ok()) return rbSteps.status();

    Status recStatus = Status::success();
    auto subSt = cynnl::vk::submitOneShot(impl_->ctx, queue, cmdPool, [&](VkCommandBuffer cmd) {
        recStatus = recordSurface(cmd, camera, width, height, settings,
                                  depthBuf.valid() ? depthBuf.slice() : cynnl::vk::BufferSlice{});
        if (!recStatus.ok()) return;
        impl_->ctx.barrierComputeToTransfer(cmd);
        VkBufferCopy cp4{0, 0, pixels * 16ull};
        VkBufferCopy cp1{0, 0, pixels * 4ull};
        impl_->ctx.table().vkCmdCopyBuffer(cmd, surfaceNormalDepthSlice().buffer, rbND.value().handle(), 1, &cp4);
        impl_->ctx.table().vkCmdCopyBuffer(cmd, surfaceShadedMaskSlice().buffer, rbSM.value().handle(), 1, &cp4);
        impl_->ctx.table().vkCmdCopyBuffer(cmd, surfaceStepsSlice().buffer, rbSteps.value().handle(), 1, &cp1);
        impl_->ctx.barrierToHost(cmd);
    });
    if (!subSt.ok()) return subSt;
    if (!recStatus.ok()) return recStatus;
    impl_->rendersInFrame = rendersBefore; // done on the GPU: its parameters are free again

    std::vector<Vec4> ndTmp(static_cast<size_t>(pixels));
    std::vector<Vec4> smTmp(static_cast<size_t>(pixels));
    SurfaceFrameOutput out;
    out.width = width;
    out.height = height;
    out.hitDepth.resize(static_cast<size_t>(pixels));
    out.worldNormal.resize(static_cast<size_t>(pixels));
    out.hitMask.resize(static_cast<size_t>(pixels));
    out.shadedRgb.resize(static_cast<size_t>(pixels));
    out.stepCounts.resize(static_cast<size_t>(pixels));

    if (auto st = rbND.value().downloadHost(ndTmp.data(), pixels * 16ull); !st.ok()) return st;
    if (auto st = rbSM.value().downloadHost(smTmp.data(), pixels * 16ull); !st.ok()) return st;
    if (auto st = rbSteps.value().downloadHost(out.stepCounts.data(), pixels * 4ull); !st.ok()) return st;

    uint64_t totalSteps = 0;
    uint32_t totalHits = 0;
    for (size_t i = 0; i < static_cast<size_t>(pixels); ++i) {
        out.worldNormal[i] = {ndTmp[i].x, ndTmp[i].y, ndTmp[i].z};
        out.hitDepth[i] = ndTmp[i].w;
        out.shadedRgb[i] = {smTmp[i].x, smTmp[i].y, smTmp[i].z};
        out.hitMask[i] = (smTmp[i].w > 0.5f) ? 1u : 0u;
        totalHits += out.hitMask[i];
        totalSteps += out.stepCounts[i];
    }
    out.totalHits = totalHits;
    out.avgStepsPerPixel = pixels > 0 ? static_cast<double>(totalSteps) / static_cast<double>(pixels) : 0.0;
    return out;
}

cynnl::ExecutionBackend VkNrmSession::activeInferBackend() const noexcept {
    return impl_ ? impl_->activeBackend : cynnl::ExecutionBackend::GpuFp16;
}

const NrmAsset& VkNrmSession::asset() const noexcept { return impl_->asset; }
const cynnl::vk::VkNetwork& VkNrmSession::network() const noexcept { return impl_->network; }
uint64_t VkNrmSession::allocatedNetworkDeviceBytes() const noexcept {
    return impl_ ? impl_->network.allocatedDeviceMemoryBytes() : 0ull;
}

} // namespace cynrm::vk
