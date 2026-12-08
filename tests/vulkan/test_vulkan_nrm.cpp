// Copyright (c) 2026 CyNRM Contributors
// SPDX-License-Identifier: MIT

#include "cynnl/vk/headless_host.hpp"
#include "cynrm/bake/baker.hpp"
#include "cynrm/core/procedural.hpp"
#include "cynrm/core/raymarch_cpu.hpp"
#include "cynrm/vk/session_vk.hpp"
#include "cynrm/vk/shader_source.hpp"

#include <doctest/doctest.h>

#include <cmath>
#include <cstdio>
#include <filesystem>

using namespace cynrm;
using namespace cynrm::vk;

namespace {

cynnl::vk::HeadlessHost& sharedHost() {
    static auto hostRes = []() {
        cynnl::vk::HeadlessHostOptions opts{};
        opts.printDeviceSummary = true;
        return cynnl::vk::HeadlessHost::create(opts);
    }();
    REQUIRE(hostRes.ok());
    return *hostRes.value();
}

} // namespace

TEST_CASE("Vulkan Mode 1 NeuralVolumetrics: GPU bake, CPU/GPU parity (FP16/DP4a/CoopVec), Skip ON vs OFF, Early-Z, Temporal") {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    auto& host = sharedHost();
    const auto& caps = host.ctx().capabilities();

    // Generate 64^3 cumulus cloud and bake on GPU
    const DenseVolume3D cloud = generateCumulusCloud(64u, {0.55f, 0.65f, 0.52f}, 1337u);
    BakeOptions bakeOpts{};
    bakeOpts.preset = QualityPreset::Balanced2x32;
    bakeOpts.backend = BakeBackend::Gpu;
    bakeOpts.trainSteps = 500u;
    bakeOpts.batchSize = 8192u;
    bakeOpts.occupancyGridDim = 32u;
    bakeOpts.vkDeviceFilter = caps.deviceName;

    auto bakeRes = bakeVolumeGpu(cloud, bakeOpts);
    REQUIRE(bakeRes.ok());
    const auto& asset = bakeRes.value().asset;
    const auto& rep = bakeRes.value().report;
    std::printf("[VulkanTest Cloud] Device=%s | FieldPSNR=%.2f dB | .cynrm=%.1f KiB | EmptySkip=%.1f%% | Time=%.0f ms\n",
                caps.deviceName.c_str(), rep.fieldPsnrDb,
                static_cast<double>(rep.cynrmBytes) / 1024.0,
                rep.emptyCellPercent, rep.trainingTimeMs);
    CHECK(rep.fieldPsnrDb > 24.0);
    CHECK(rep.emptyCellPercent > 40.0);

    const uint32_t W = 96u, H = 96u;
    const CameraParams cam = CameraParams::lookAt({0.0f, 0.15f, 2.8f}, {0.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, 45.0f, 1.0f);

    RaymarchSettings rs{};
    rs.maxSteps = 24u;
    rs.enableJitter = false;
    rs.enableEmptySpaceSkipping = true;

    // Ground truth dense volume render & CPU neural reference
    const auto gtFrame = renderDenseVolumeCpu(cloud, &asset.occupancyGrid, cam, W, H, rs);
    auto cpuSessRes = CpuNrmSession::create(asset);
    REQUIRE(cpuSessRes.ok());
    const auto cpuFp16Frame = cpuSessRes.value().renderVolumetric(cam, W, H, rs, {}, cynnl::CpuPrecisionMode::Fp16Emulated);

    // Test every supported inline GPU backend via cynnlEvalInline BDA
    std::vector<cynnl::ExecutionBackend> backendsToTest = {cynnl::ExecutionBackend::GpuFp16};
    if (caps.supportsDp4a) {
        backendsToTest.push_back(cynnl::ExecutionBackend::GpuDp4a);
    }
    if (caps.supportsCoopVec) {
        backendsToTest.push_back(cynnl::ExecutionBackend::GpuCoopVec);
    }

    for (auto backend : backendsToTest) {
        VkNrmSessionCreateInfo ci{};
        ci.maxWidth = W;
        ci.maxHeight = H;
        ci.inferBackend = backend;
        ci.autoUploadFromAsset = true;
        ci.uploadQueue = host.queue();
        ci.uploadCmdPool = host.commandPool();

        auto sessRes = VkNrmSession::create(host.ctx(), asset, ci);
        REQUIRE(sessRes.ok());
        auto& sess = sessRes.value();
        CHECK(sess.activeInferBackend() == backend);

        auto gpuFrameRes = sess.renderVolumetricSync(host.queue(), host.commandPool(), cam, W, H, rs);
        REQUIRE(gpuFrameRes.ok());
        const auto& gpuFrame = gpuFrameRes.value();

        const auto parityCpuGpu = computeImageQuality(cpuFp16Frame.compositedRgb, gpuFrame.compositedRgb, W, H);
        const auto qualityVsGt = computeImageQuality(gtFrame.compositedRgb, gpuFrame.compositedRgb, W, H);
        std::printf("  [Mode1 %s] CPU-vs-GPU PSNR=%.2f dB SSIM=%.4f | vs-GT PSNR=%.2f dB SSIM=%.4f | avgSteps=%.2f\n",
                    cynnl::executionBackendName(backend),
                    parityCpuGpu.psnrDb, parityCpuGpu.ssim,
                    qualityVsGt.psnrDb, qualityVsGt.ssim,
                    gpuFrame.avgStepsPerPixel);

        // DP4a INT8 has slightly larger quantization tolerance than FP16 / CoopVec
        const double minParityPsnr = (backend == cynnl::ExecutionBackend::GpuDp4a) ? 24.0 : 38.0;
        CHECK(parityCpuGpu.psnrDb > minParityPsnr);
        CHECK(qualityVsGt.psnrDb > 22.0);
        CHECK(qualityVsGt.ssim > 0.88);

        // Verify empty-space skipping saves substantial steps on GPU
        if (backend == cynnl::ExecutionBackend::GpuFp16) {
            RaymarchSettings noSkipRs = rs;
            noSkipRs.enableEmptySpaceSkipping = false;
            auto noSkipRes = sess.renderVolumetricSync(host.queue(), host.commandPool(), cam, W, H, noSkipRs);
            REQUIRE(noSkipRes.ok());
            CHECK(gpuFrame.avgStepsPerPixel < noSkipRes.value().avgStepsPerPixel * 0.65);

            // Early-Z Depth Buffer test: opaque sphere at center (radius 0.55 at origin)
            std::vector<float> sceneDepth(W * H, cam.farPlane);
            uint32_t spherePixels = 0;
            for (uint32_t y = 0; y < H; ++y) {
                for (uint32_t x = 0; x < W; ++x) {
                    const Ray r = cam.generateRay((x + 0.5f) / W, (y + 0.5f) / H);
                    // Sphere centered at (0, 0, 1.4), radius 0.35 -> strictly in front of the volume!
                    const Vec3 oc = r.origin - Vec3{0.0f, 0.0f, 1.4f};
                    const float b = dot(oc, r.dir);
                    const float c = dot(oc, oc) - 0.35f * 0.35f;
                    const float disc = b * b - c;
                    if (disc > 0.0f) {
                        const float tHit = -b - std::sqrt(disc);
                        if (tHit > 0.0f) {
                            sceneDepth[y * W + x] = tHit;
                            ++spherePixels;
                        }
                    }
                }
            }
            REQUIRE(spherePixels > 50u);

            auto earlyZRes = sess.renderVolumetricSync(host.queue(), host.commandPool(), cam, W, H, rs, sceneDepth);
            REQUIRE(earlyZRes.ok());
            for (uint32_t i = 0; i < W * H; ++i) {
                if (sceneDepth[i] < 1.8f) {
                    CHECK(earlyZRes.value().radianceTransmittance[i].w == doctest::Approx(1.0f).epsilon(1e-4f));
                    CHECK(earlyZRes.value().stepCounts[i] == 0u);
                }
            }

            // Quarter-Res + Temporal Reprojection + Bilateral Upsample (8 frames)
            sess.resetTemporalHistory();
            RaymarchSettings qRs = rs;
            qRs.enableJitter = true;
            qRs.resolutionScale = ResolutionScale::Quarter;
            qRs.temporalBlendAlpha = 0.25f;
            VolumetricFrameOutput lastQuarter;
            for (uint32_t f = 0; f < 8u; ++f) {
                sess.beginFrame(f);
                qRs.frameIndex = f;
                auto qRes = sess.renderVolumetricSync(host.queue(), host.commandPool(), cam, W, H, qRs);
                REQUIRE(qRes.ok());
                lastQuarter = std::move(qRes.value());
            }
            const auto qQual = computeImageQuality(gpuFrame.compositedRgb, lastQuarter.compositedRgb, W, H);
            std::printf("  [Mode1 Quarter+Temporal 8f] vs Full-Res PSNR=%.2f dB SSIM=%.4f | effSteps/fullPx=%.2f\n",
                        qQual.psnrDb, qQual.ssim, lastQuarter.avgStepsPerPixel);
            CHECK(qQual.psnrDb > 23.0);
            CHECK(lastQuarter.avgStepsPerPixel < gpuFrame.avgStepsPerPixel * 0.12);
        }
    }

    CHECK(host.validationErrorCount() == 0u);
}

TEST_CASE("Vulkan Mode 1 Smoke & Fire Plume quality") {
    auto& host = sharedHost();
    const DenseVolume3D smoke = generateSmokeFirePlume(64u, 4242u);
    BakeOptions opts{};
    opts.preset = QualityPreset::Balanced2x32;
    opts.backend = BakeBackend::Gpu;
    opts.trainSteps = 500u;
    opts.batchSize = 8192u;
    opts.occupancyGridDim = 32u;
    opts.vkDeviceFilter = host.ctx().capabilities().deviceName;

    auto bakeRes = bakeVolumeGpu(smoke, opts);
    REQUIRE(bakeRes.ok());

    const uint32_t W = 80u, H = 80u;
    const CameraParams cam = CameraParams::lookAt({0.0f, 0.0f, 2.9f}, {0.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, 45.0f, 1.0f);
    RaymarchSettings rs{};
    rs.maxSteps = 24u;
    rs.enableJitter = false;
    rs.backgroundColor = {0.03f, 0.04f, 0.07f};
    rs.backgroundHorizon = {0.08f, 0.10f, 0.15f};

    const auto gtFrame = renderDenseVolumeCpu(smoke, &bakeRes.value().asset.occupancyGrid, cam, W, H, rs);

    VkNrmSessionCreateInfo ci{};
    ci.maxWidth = W;
    ci.maxHeight = H;
    ci.inferBackend = cynnl::ExecutionBackend::Auto;
    ci.autoUploadFromAsset = true;
    ci.uploadQueue = host.queue();
    ci.uploadCmdPool = host.commandPool();

    auto sessRes = VkNrmSession::create(host.ctx(), bakeRes.value().asset, ci);
    REQUIRE(sessRes.ok());
    auto gpuRes = sessRes.value().renderVolumetricSync(host.queue(), host.commandPool(), cam, W, H, rs);
    REQUIRE(gpuRes.ok());

    const auto qual = computeImageQuality(gtFrame.compositedRgb, gpuRes.value().compositedRgb, W, H);
    std::printf("[VulkanTest SmokeFire] vs-GT PSNR=%.2f dB SSIM=%.4f\n", qual.psnrDb, qual.ssim);
    CHECK(qual.psnrDb > 22.0);
    CHECK(qual.ssim > 0.85);
}

TEST_CASE("Vulkan Mode 2 NeuralSurfaceRaymarch: CPU/GPU parity, Over-Relaxation & External SpirvLibrary") {
    auto& host = sharedHost();
    const DenseVolume3D arch = generateOrganicArchSdf(64u, 7777u);
    BakeOptions opts{};
    opts.preset = QualityPreset::Balanced2x32;
    opts.backend = BakeBackend::Gpu;
    opts.trainSteps = 500u;
    opts.batchSize = 8192u;
    opts.occupancyGridDim = 32u;
    opts.vkDeviceFilter = host.ctx().capabilities().deviceName;

    auto bakeRes = bakeVolumeGpu(arch, opts);
    REQUIRE(bakeRes.ok());
    const auto& asset = bakeRes.value().asset;

    // Also test loading SPIR-V from disk via SpirvLibrary (verifies CYNRM_EMBED_SPIRV=OFF path!)
    SpirvLibrary spvLib;
    auto loadedCount = spvLib.loadDirectory(std::filesystem::path(CYNRM_TEST_SPIRV_DIR), /*requireAll=*/true);
    REQUIRE(loadedCount.ok());
    CHECK(loadedCount.value() == spirvPrograms().size());

    const uint32_t W = 96u, H = 96u;
    const CameraParams cam = CameraParams::lookAt({0.0f, 0.15f, 2.7f}, {0.0f, -0.05f, 0.0f}, {0.0f, 1.0f, 0.0f}, 45.0f, 1.0f);

    VkNrmSessionCreateInfo ci{};
    ci.maxWidth = W;
    ci.maxHeight = H;
    ci.inferBackend = cynnl::ExecutionBackend::Auto;
    ci.shaderSource = &spvLib;
    ci.autoUploadFromAsset = true;
    ci.uploadQueue = host.queue();
    ci.uploadCmdPool = host.commandPool();

    auto sessRes = VkNrmSession::create(host.ctx(), asset, ci);
    REQUIRE(sessRes.ok());
    auto& sess = sessRes.value();

    RaymarchSettings vanilla{};
    vanilla.enableEmptySpaceSkipping = false;
    vanilla.enableOverRelaxation = false;
    auto gpuVanillaRes = sess.renderSurfaceSync(host.queue(), host.commandPool(), cam, W, H, vanilla);
    REQUIRE(gpuVanillaRes.ok());

    RaymarchSettings accel{};
    accel.enableEmptySpaceSkipping = true;
    accel.enableOverRelaxation = true;
    auto gpuAccelRes = sess.renderSurfaceSync(host.queue(), host.commandPool(), cam, W, H, accel);
    REQUIRE(gpuAccelRes.ok());

    auto cpuSessRes = CpuNrmSession::create(asset);
    REQUIRE(cpuSessRes.ok());
    const auto cpuAccel = cpuSessRes.value().renderSurface(cam, W, H, accel, {}, cynnl::CpuPrecisionMode::Fp16Emulated);

    const auto& v = gpuVanillaRes.value();
    const auto& a = gpuAccelRes.value();
    std::printf("[VulkanTest Surface] Backend=%s | VanillaSteps=%.2f -> AccelSteps=%.2f | Hits=%u\n",
                cynnl::executionBackendName(sess.activeInferBackend()),
                v.avgStepsPerPixel, a.avgStepsPerPixel, a.totalHits);

    REQUIRE(a.totalHits > 400u);
    CHECK(a.avgStepsPerPixel < v.avgStepsPerPixel * 0.72);

    // Check CPU vs GPU parity on surface hit depth & shaded normals
    const auto surfParity = computeImageQuality(cpuAccel.shadedRgb, a.shadedRgb, W, H);
    std::printf("  [Surface CPU-vs-GPU] Shaded PSNR=%.2f dB SSIM=%.4f\n", surfParity.psnrDb, surfParity.ssim);
    CHECK(surfParity.psnrDb > 28.0);
    CHECK(host.validationErrorCount() == 0u);
}
