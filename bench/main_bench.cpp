// Copyright (c) 2026 CyNRM Contributors
// SPDX-License-Identifier: MIT

#include "cynnl/vk/headless_host.hpp"
#include "cynnl/vk/profiler.hpp"
#include "cynrm/bake/baker.hpp"
#include "cynrm/core/procedural.hpp"
#include "cynrm/core/raymarch_cpu.hpp"
#include "cynrm/vk/session_vk.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

using namespace cynrm;
using namespace cynrm::vk;

namespace {

struct BenchTiming {
    double gpuMs = 0.0;
    double avgSteps = 0.0;
};

BenchTiming measureVolumetricGpu(cynnl::vk::HeadlessHost& host,
                                 VkNrmSession& sess,
                                 cynnl::vk::VkTimestampProfiler& prof,
                                 const CameraParams& cam,
                                 uint32_t width, uint32_t height,
                                 const RaymarchSettings& baseSettings,
                                 uint32_t warmupFrames = 3u,
                                 uint32_t timedFrames = 12u)
{
    sess.resetTemporalHistory();
    RaymarchSettings rs = baseSettings;

    // Warmup
    for (uint32_t f = 0; f < warmupFrames; ++f) {
        sess.beginFrame(f);
        rs.frameIndex = f;
        (void)host.submitAndWait([&](VkCommandBuffer cmd) {
            (void)sess.recordVolumetric(cmd, cam, width, height, rs);
        });
    }

    // Timed GPU frames via Vulkan timestamp queries
    std::vector<double> samplesMs;
    samplesMs.reserve(timedFrames);
    for (uint32_t f = 0; f < timedFrames; ++f) {
        sess.beginFrame(warmupFrames + f);
        rs.frameIndex = warmupFrames + f;
        auto st = host.submitAndWait([&](VkCommandBuffer cmd) {
            prof.reset(cmd, 2u);
            prof.writeTimestamp(cmd, 0u, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT);
            (void)sess.recordVolumetric(cmd, cam, width, height, rs);
            prof.writeTimestamp(cmd, 1u, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT);
        });
        if (!st.ok()) continue;
        auto ticks = prof.readResults(2u);
        if (ticks.ok() && ticks.value().size() >= 2u) {
            samplesMs.push_back(prof.ticksToMs(ticks.value()[0], ticks.value()[1]));
        }
    }

    std::sort(samplesMs.begin(), samplesMs.end());
    const double medianMs = samplesMs.empty() ? 0.0 : samplesMs[samplesMs.size() / 2u];

    // Also measure average steps on one readback frame
    rs.frameIndex = warmupFrames + timedFrames;
    sess.beginFrame(rs.frameIndex);
    auto rb = sess.renderVolumetricSync(host.queue(), host.commandPool(), cam, width, height, rs);
    const double avgSteps = rb.ok() ? rb.value().avgStepsPerPixel : 0.0;
    return {medianMs, avgSteps};
}

BenchTiming measureSurfaceGpu(cynnl::vk::HeadlessHost& host,
                              VkNrmSession& sess,
                              cynnl::vk::VkTimestampProfiler& prof,
                              const CameraParams& cam,
                              uint32_t width, uint32_t height,
                              const RaymarchSettings& rs,
                              uint32_t warmupFrames = 3u,
                              uint32_t timedFrames = 12u)
{
    for (uint32_t f = 0; f < warmupFrames; ++f) {
        sess.beginFrame(f);
        (void)host.submitAndWait([&](VkCommandBuffer cmd) {
            (void)sess.recordSurface(cmd, cam, width, height, rs);
        });
    }

    std::vector<double> samplesMs;
    samplesMs.reserve(timedFrames);
    for (uint32_t f = 0; f < timedFrames; ++f) {
        sess.beginFrame(warmupFrames + f);
        auto st = host.submitAndWait([&](VkCommandBuffer cmd) {
            prof.reset(cmd, 2u);
            prof.writeTimestamp(cmd, 0u, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT);
            (void)sess.recordSurface(cmd, cam, width, height, rs);
            prof.writeTimestamp(cmd, 1u, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT);
        });
        if (!st.ok()) continue;
        auto ticks = prof.readResults(2u);
        if (ticks.ok() && ticks.value().size() >= 2u) {
            samplesMs.push_back(prof.ticksToMs(ticks.value()[0], ticks.value()[1]));
        }
    }

    std::sort(samplesMs.begin(), samplesMs.end());
    const double medianMs = samplesMs.empty() ? 0.0 : samplesMs[samplesMs.size() / 2u];

    auto rb = sess.renderSurfaceSync(host.queue(), host.commandPool(), cam, width, height, rs);
    const double avgSteps = rb.ok() ? rb.value().avgStepsPerPixel : 0.0;
    return {medianMs, avgSteps};
}

} // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::string deviceFilter;
    std::string dumpDir;
    uint32_t volRes = 128u;
    uint32_t trainSteps = 700u;
    uint32_t warmupFrames = 3u;
    uint32_t timedFrames = 12u;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--device" && i + 1 < argc) {
            deviceFilter = argv[++i];
        } else if (arg == "--dump-images" && i + 1 < argc) {
            dumpDir = argv[++i];
        } else if (arg == "--res" && i + 1 < argc) {
            volRes = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (arg == "--steps" && i + 1 < argc) {
            trainSteps = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (arg == "--frames" && i + 1 < argc) {
            timedFrames = std::max(1u, static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10)));
        } else if (arg == "--warmup" && i + 1 < argc) {
            warmupFrames = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        }
    }

    cynnl::vk::HeadlessHostOptions hostOpts{};
    hostOpts.deviceNameFilter = deviceFilter;
    hostOpts.printDeviceSummary = true;
    auto hostRes = cynnl::vk::HeadlessHost::create(hostOpts);
    if (!hostRes.ok()) {
        std::fprintf(stderr, "Failed to create Vulkan HeadlessHost: %s\n", hostRes.status().message.c_str());
        return 1;
    }
    auto& host = *hostRes.value();
    const auto& caps = host.ctx().capabilities();

    auto profRes = cynnl::vk::VkTimestampProfiler::create(host.ctx(), 16u);
    if (!profRes.ok()) {
        std::fprintf(stderr, "Failed to create VkTimestampProfiler: %s\n", profRes.status().message.c_str());
        return 1;
    }
    auto& prof = profRes.value();

    std::printf("\n==============================================================================\n");
    std::printf("CyNRM Benchmark Suite | GPU: %s\n", caps.deviceName.c_str());
    std::printf("  FP16=%s | DP4a=%s | CoopVec=%s | BDA=%s\n",
                caps.supportsFp16 ? "ON" : "OFF",
                caps.supportsDp4a ? "ON" : "OFF",
                caps.supportsCoopVec ? "ON" : "OFF",
                caps.supportsBufferDeviceAddress ? "ON" : "OFF");
    std::printf("==============================================================================\n\n");

    // -----------------------------------------------------------------------
    // 1. Generate 128^3 Procedural Volumes & Compression Table
    // -----------------------------------------------------------------------
    std::printf("[1/4] Generating %u^3 Cumulus Cloud, Smoke+Fire, and Organic Arch SDF...\n", volRes);
    const DenseVolume3D cloud = generateCumulusCloud(volRes, {0.55f, 0.65f, 0.52f}, 1337u);
    const DenseVolume3D smoke = generateSmokeFirePlume(std::min(volRes, 96u), 4242u);
    const DenseVolume3D arch  = generateOrganicArchSdf(std::min(volRes, 96u), 7777u);

    const uint64_t dense128Bytes = 128ull * 128ull * 128ull * 4ull * 2ull; // 16 MiB
    const uint64_t dense256Bytes = 256ull * 256ull * 256ull * 4ull * 2ull; // 128 MiB

    const QualityPreset presets[3] = {
        QualityPreset::Tiny2x16,
        QualityPreset::Balanced2x32,
        QualityPreset::Ultra3x64
    };

    std::vector<NrmAsset> cloudAssets(3);
    std::printf("\n--- Compression Benchmark (Mode 1 Cumulus Cloud vs Dense FP16 4-ch) ---\n");
    std::printf("%-14s | %-10s | %-10s | %-11s | %-11s | %-10s | %-10s\n",
                "Preset", ".cynrm KiB", "Ratio/128^3", "Ratio/256^3", "Field PSNR", "EmptySkip%", "Bake (ms)");
    std::printf("---------------+------------+------------+-------------+-------------+------------+-----------\n");

    for (int i = 0; i < 3; ++i) {
        BakeOptions bo{};
        bo.preset = presets[i];
        bo.backend = BakeBackend::Gpu;
        bo.trainSteps = trainSteps;
        bo.batchSize = 8192u;
        bo.occupancyGridDim = 32u;
        bo.vkDeviceFilter = caps.deviceName;
        auto res = bakeVolumeGpu(cloud, bo);
        if (!res.ok()) {
            std::fprintf(stderr, "Bake failed for preset %s: %s\n",
                         qualityPresetName(presets[i]), res.status().message.c_str());
            return 1;
        }
        const auto& r = res.value().report;
        std::printf("%-14s | %10.1f | %9.1fx | %10.1fx | %8.2f dB | %9.1f%% | %9.0f\n",
                    qualityPresetName(presets[i]),
                    static_cast<double>(r.cynrmBytes) / 1024.0,
                    static_cast<double>(dense128Bytes) / static_cast<double>(r.cynrmBytes),
                    static_cast<double>(dense256Bytes) / static_cast<double>(r.cynrmBytes),
                    r.fieldPsnrDb, r.emptyCellPercent, r.trainingTimeMs);
        cloudAssets[i] = std::move(res.value().asset);
    }

    // -----------------------------------------------------------------------
    // 2. Mode 1 Volumetrics Performance (1080p & 1440p)
    // -----------------------------------------------------------------------
    std::vector<cynnl::ExecutionBackend> backends;
    if (caps.supportsCoopVec) backends.push_back(cynnl::ExecutionBackend::GpuCoopVec);
    backends.push_back(cynnl::ExecutionBackend::GpuFp16);
    if (caps.supportsDp4a) backends.push_back(cynnl::ExecutionBackend::GpuDp4a);

    const CameraParams camCloud = CameraParams::lookAt(
        {0.0f, 0.14f, 2.75f}, {0.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, 45.0f, 16.0f / 9.0f);

    struct ResCase { const char* name; uint32_t w; uint32_t h; };
    const ResCase resolutions[2] = {
        {"1080p", 1920u, 1080u},
        {"1440p", 2560u, 1440u}
    };

    std::printf("\n--- Mode 1 NeuralVolumetrics Runtime (steps=24, Empty-Space Skip ON) ---\n");
    std::printf("%-6s | %-13s | %-8s | %-10s | %-12s | %-15s\n",
                "Res", "Preset", "Backend", "Full (ms)", "Half+T (ms)", "Quarter+T (ms)");
    std::printf("-------+---------------+----------+------------+--------------+----------------\n");

    for (const auto& rc : resolutions) {
        for (int pIdx = 0; pIdx < 3; ++pIdx) {
            for (auto backend : backends) {
                VkNrmSessionCreateInfo ci{};
                ci.maxWidth = rc.w;
                ci.maxHeight = rc.h;
                ci.inferBackend = backend;
                ci.autoUploadFromAsset = true;
                ci.uploadQueue = host.queue();
                ci.uploadCmdPool = host.commandPool();

                auto sessRes = VkNrmSession::create(host.ctx(), cloudAssets[pIdx], ci);
                if (!sessRes.ok()) continue;
                auto& sess = sessRes.value();

                RaymarchSettings rs{};
                rs.maxSteps = 24u;
                rs.enableEmptySpaceSkipping = true;
                rs.enableJitter = true;

                rs.resolutionScale = ResolutionScale::Full;
                const auto tFull = measureVolumetricGpu(host, sess, prof, camCloud, rc.w, rc.h, rs, warmupFrames, timedFrames);

                rs.resolutionScale = ResolutionScale::Half;
                const auto tHalf = measureVolumetricGpu(host, sess, prof, camCloud, rc.w, rc.h, rs, warmupFrames, timedFrames);

                rs.resolutionScale = ResolutionScale::Quarter;
                const auto tQuarter = measureVolumetricGpu(host, sess, prof, camCloud, rc.w, rc.h, rs, warmupFrames, timedFrames);

                std::printf("%-6s | %-13s | %-8s | %7.3f ms | %9.3f ms | %12.3f ms\n",
                            rc.name, qualityPresetName(presets[pIdx]),
                            cynnl::executionBackendName(backend),
                            tFull.gpuMs, tHalf.gpuMs, tQuarter.gpuMs);
            }
        }
    }

    // -----------------------------------------------------------------------
    // 3. Empty-Space Skipping ON vs OFF Speedup (1080p Balanced 2x32)
    // -----------------------------------------------------------------------
    std::printf("\n--- Empty-Space Skipping Gain (1080p Full-Res, Balanced 2x32) ---\n");
    {
        VkNrmSessionCreateInfo ci{};
        ci.maxWidth = 1920u;
        ci.maxHeight = 1080u;
        ci.inferBackend = cynnl::ExecutionBackend::Auto;
        ci.autoUploadFromAsset = true;
        ci.uploadQueue = host.queue();
        ci.uploadCmdPool = host.commandPool();
        auto sessRes = VkNrmSession::create(host.ctx(), cloudAssets[1], ci);
        if (sessRes.ok()) {
            RaymarchSettings rs{};
            rs.maxSteps = 24u;
            rs.resolutionScale = ResolutionScale::Full;
            rs.enableJitter = true;

            rs.enableEmptySpaceSkipping = false;
            const auto offT = measureVolumetricGpu(host, sessRes.value(), prof, camCloud, 1920u, 1080u, rs, warmupFrames, timedFrames);

            rs.enableEmptySpaceSkipping = true;
            const auto onT = measureVolumetricGpu(host, sessRes.value(), prof, camCloud, 1920u, 1080u, rs, warmupFrames, timedFrames);

            std::printf("  Backend: %s\n", cynnl::executionBackendName(sessRes.value().activeInferBackend()));
            std::printf("  Skip OFF : %.3f ms (avg %.2f MLP steps/px)\n", offT.gpuMs, offT.avgSteps);
            std::printf("  Skip ON  : %.3f ms (avg %.2f MLP steps/px)\n", onT.gpuMs, onT.avgSteps);
            std::printf("  Speedup  : %.2fx faster (%.1f%% fewer MLP steps)\n",
                        offT.gpuMs / std::max(onT.gpuMs, 1e-4),
                        (1.0 - onT.avgSteps / std::max(offT.avgSteps, 1e-4)) * 100.0);
        }
    }

    // -----------------------------------------------------------------------
    // 4. Mode 2 Surface Raymarching (1080p Vanilla vs Over-Relaxed + Skip)
    // -----------------------------------------------------------------------
    std::printf("\n--- Mode 2 NeuralSurfaceRaymarch (1080p, Balanced 2x32 Organic Arch SDF) ---\n");
    BakeOptions archBo{};
    archBo.preset = QualityPreset::Balanced2x32;
    archBo.backend = BakeBackend::Gpu;
    archBo.trainSteps = trainSteps;
    archBo.batchSize = 8192u;
    archBo.occupancyGridDim = 32u;
    archBo.vkDeviceFilter = caps.deviceName;
    auto archBake = bakeVolumeGpu(arch, archBo);
    if (!archBake.ok()) {
        std::fprintf(stderr, "Arch SDF bake failed: %s\n", archBake.status().message.c_str());
        return 1;
    }

    const CameraParams camArch = CameraParams::lookAt(
        {0.45f, 0.20f, 2.65f}, {0.0f, -0.05f, 0.0f}, {0.0f, 1.0f, 0.0f}, 45.0f, 16.0f / 9.0f);

    std::printf("%-8s | %-18s | %-18s | %-10s\n",
                "Backend", "Vanilla (ms/st)", "OverRelax+Skip", "Speedup");
    std::printf("---------+--------------------+--------------------+-----------\n");
    for (auto backend : backends) {
        VkNrmSessionCreateInfo ci{};
        ci.maxWidth = 1920u;
        ci.maxHeight = 1080u;
        ci.inferBackend = backend;
        ci.autoUploadFromAsset = true;
        ci.uploadQueue = host.queue();
        ci.uploadCmdPool = host.commandPool();
        auto sessRes = VkNrmSession::create(host.ctx(), archBake.value().asset, ci);
        if (!sessRes.ok()) continue;

        RaymarchSettings vanRs{};
        vanRs.enableEmptySpaceSkipping = false;
        vanRs.enableOverRelaxation = false;
        const auto tVan = measureSurfaceGpu(host, sessRes.value(), prof, camArch, 1920u, 1080u, vanRs, warmupFrames, timedFrames);

        RaymarchSettings accRs{};
        accRs.enableEmptySpaceSkipping = true;
        accRs.enableOverRelaxation = true;
        const auto tAcc = measureSurfaceGpu(host, sessRes.value(), prof, camArch, 1920u, 1080u, accRs, warmupFrames, timedFrames);

        std::printf("%-8s | %6.3f ms (%5.1f) | %6.3f ms (%5.1f) | %8.2fx\n",
                    cynnl::executionBackendName(backend),
                    tVan.gpuMs, tVan.avgSteps,
                    tAcc.gpuMs, tAcc.avgSteps,
                    tVan.gpuMs / std::max(tAcc.gpuMs, 1e-4));
    }

    // -----------------------------------------------------------------------
    // 5. Optional PPM Visual Dumps
    // -----------------------------------------------------------------------
    if (!dumpDir.empty()) {
        const std::filesystem::path outDir(dumpDir);
        std::filesystem::create_directories(outDir);
        const uint32_t dW = 640u, dH = 360u;
        std::printf("\n[Dump] Writing visual verification PPM images (%ux%u) to '%s'...\n",
                    dW, dH, dumpDir.c_str());

        RaymarchSettings rsCloud{};
        rsCloud.maxSteps = 28u;
        rsCloud.enableEmptySpaceSkipping = true;
        rsCloud.enableJitter = false;

        // 1. gt_cloud.ppm
        const auto gtCloud = renderDenseVolumeCpu(cloud, &cloudAssets[1].occupancyGrid, camCloud, dW, dH, rsCloud);
        (void)writePpmRgb(outDir / "gt_cloud.ppm", gtCloud.compositedRgb, dW, dH, true);

        // 2. cynrm_cloud_full.ppm + step_count_heatmap.ppm
        VkNrmSessionCreateInfo ci{};
        ci.maxWidth = dW;
        ci.maxHeight = dH;
        ci.inferBackend = cynnl::ExecutionBackend::Auto;
        ci.autoUploadFromAsset = true;
        ci.uploadQueue = host.queue();
        ci.uploadCmdPool = host.commandPool();
        auto cloudSessRes = VkNrmSession::create(host.ctx(), cloudAssets[1], ci);
        if (cloudSessRes.ok()) {
            auto fullRes = cloudSessRes.value().renderVolumetricSync(host.queue(), host.commandPool(), camCloud, dW, dH, rsCloud);
            if (fullRes.ok()) {
                const auto q = computeImageQuality(gtCloud.compositedRgb, fullRes.value().compositedRgb, dW, dH);
                std::printf("  cynrm_cloud_full.ppm             : PSNR=%.2f dB, SSIM=%.4f, avgSteps=%.2f\n",
                            q.psnrDb, q.ssim, fullRes.value().avgStepsPerPixel);
                (void)writePpmRgb(outDir / "cynrm_cloud_full.ppm", fullRes.value().compositedRgb, dW, dH, true);
                (void)writeStepHeatmapPpm(outDir / "step_count_heatmap.ppm", fullRes.value().stepCounts, dW, dH, 28u);
            }

            // 3. cynrm_cloud_quarter_temporal.ppm (16 frames accumulation)
            cloudSessRes.value().resetTemporalHistory();
            RaymarchSettings rsQ = rsCloud;
            rsQ.enableJitter = true;
            rsQ.resolutionScale = ResolutionScale::Quarter;
            rsQ.temporalBlendAlpha = 0.16f;
            VolumetricFrameOutput lastQ;
            for (uint32_t f = 0; f < 16u; ++f) {
                cloudSessRes.value().beginFrame(f);
                rsQ.frameIndex = f;
                auto qr = cloudSessRes.value().renderVolumetricSync(host.queue(), host.commandPool(), camCloud, dW, dH, rsQ);
                if (qr.ok()) lastQ = std::move(qr.value());
            }
            const auto qQ = computeImageQuality(gtCloud.compositedRgb, lastQ.compositedRgb, dW, dH);
            std::printf("  cynrm_cloud_quarter_temporal.ppm : PSNR=%.2f dB, SSIM=%.4f, effSteps/fullPx=%.2f\n",
                        qQ.psnrDb, qQ.ssim, lastQ.avgStepsPerPixel);
            (void)writePpmRgb(outDir / "cynrm_cloud_quarter_temporal.ppm", lastQ.compositedRgb, dW, dH, true);
        }

        // 4. cynrm_smoke_fire.ppm
        BakeOptions smokeBo{};
        smokeBo.preset = QualityPreset::Balanced2x32;
        smokeBo.backend = BakeBackend::Gpu;
        smokeBo.trainSteps = trainSteps;
        smokeBo.batchSize = 8192u;
        smokeBo.occupancyGridDim = 32u;
        smokeBo.vkDeviceFilter = caps.deviceName;
        auto smokeBake = bakeVolumeGpu(smoke, smokeBo);
        if (smokeBake.ok()) {
            auto smokeSess = VkNrmSession::create(host.ctx(), smokeBake.value().asset, ci);
            if (smokeSess.ok()) {
                RaymarchSettings rsSmoke{};
                rsSmoke.maxSteps = 28u;
                rsSmoke.enableEmptySpaceSkipping = true;
                rsSmoke.enableJitter = false;
                rsSmoke.backgroundColor = {0.02f, 0.03f, 0.05f};
                rsSmoke.backgroundHorizon = {0.06f, 0.07f, 0.10f};
                const CameraParams camSmoke = CameraParams::lookAt(
                    {0.0f, 0.0f, 2.85f}, {0.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, 45.0f, 16.0f / 9.0f);
                auto smOut = smokeSess.value().renderVolumetricSync(host.queue(), host.commandPool(), camSmoke, dW, dH, rsSmoke);
                if (smOut.ok()) {
                    std::printf("  cynrm_smoke_fire.ppm             : avgSteps=%.2f\n", smOut.value().avgStepsPerPixel);
                    (void)writePpmRgb(outDir / "cynrm_smoke_fire.ppm", smOut.value().compositedRgb, dW, dH, true);
                }
            }
        }

        // 5. cynrm_surface_normals.ppm
        auto archSess = VkNrmSession::create(host.ctx(), archBake.value().asset, ci);
        if (archSess.ok()) {
            RaymarchSettings rsArch{};
            rsArch.enableEmptySpaceSkipping = true;
            rsArch.enableOverRelaxation = true;
            auto sOut = archSess.value().renderSurfaceSync(host.queue(), host.commandPool(), camArch, dW, dH, rsArch);
            if (sOut.ok()) {
                std::printf("  cynrm_surface_normals.ppm        : hits=%u, avgSteps=%.2f\n",
                            sOut.value().totalHits, sOut.value().avgStepsPerPixel);
                (void)writePpmRgb(outDir / "cynrm_surface_normals.ppm", sOut.value().shadedRgb, dW, dH, false);
            }
        }
    }

    return 0;
}
