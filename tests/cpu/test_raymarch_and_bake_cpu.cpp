// Copyright (c) 2026 CyNRM Contributors
// SPDX-License-Identifier: MIT

#include "cynrm/bake/baker.hpp"
#include "cynrm/core/procedural.hpp"
#include "cynrm/core/raymarch_cpu.hpp"

#include <doctest/doctest.h>

#include <cmath>

using namespace cynrm;

TEST_CASE("Mode 1 Volumetric: Transmittance conservation, Empty-Space Skipping exactness, and Early-Z") {
    const DenseVolume3D cloud = generateCumulusCloud(48u, {0.55f, 0.65f, 0.52f}, 1337u);
    auto occRes = OccupancyMajorantGrid3D::buildFromDenseVolume(cloud, 32u);
    REQUIRE(occRes.ok());
    const auto& occ = occRes.value();

    const CameraParams cam = CameraParams::lookAt({0.0f, 0.15f, 2.8f}, {0.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, 45.0f, 1.0f);
    RaymarchSettings settings{};
    settings.maxSteps = 24u;
    settings.enableJitter = false;

    // 1. Render with empty-space skipping OFF vs ON -> images must match closely while steps drop!
    settings.enableEmptySpaceSkipping = false;
    const auto frameNoSkip = renderDenseVolumeCpu(cloud, &occ, cam, 48u, 48u, settings);

    settings.enableEmptySpaceSkipping = true;
    const auto frameSkip = renderDenseVolumeCpu(cloud, &occ, cam, 48u, 48u, settings);

    for (size_t i = 0; i < frameSkip.radianceTransmittance.size(); ++i) {
        const float T = frameSkip.radianceTransmittance[i].w;
        CHECK(T >= 0.0f);
        CHECK(T <= 1.0f);
        CHECK(std::isfinite(frameSkip.compositedRgb[i].x));
        CHECK(std::isfinite(frameSkip.compositedRgb[i].y));
        CHECK(std::isfinite(frameSkip.compositedRgb[i].z));
    }

    const auto quality = computeImageQuality(frameNoSkip.compositedRgb, frameSkip.compositedRgb, 48u, 48u);
    CHECK(quality.psnrDb > 38.0);
    CHECK(frameSkip.avgStepsPerPixel < frameNoSkip.avgStepsPerPixel * 0.65);

    // 2. Early-Z Depth Buffer test: place an opaque wall in front of the volume (depth = 1.0, before AABB entry ~1.8)
    std::vector<float> frontDepth(48u * 48u, 1.0f);
    const auto frameOccluded = renderDenseVolumeCpu(cloud, &occ, cam, 48u, 48u, settings, SceneDepthView{frontDepth});
    CHECK(frameOccluded.avgStepsPerPixel == doctest::Approx(0.0));
    for (const auto& rt : frameOccluded.radianceTransmittance) {
        CHECK(rt.w == doctest::Approx(1.0f)); // completely occluded -> zero volume contribution
    }
}

TEST_CASE("Mode 2 Surface: Over-Relaxed Sphere Tracing rollback & Empty-Space Skipping parity") {
    const DenseVolume3D sdf = generateOrganicArchSdf(48u, 7777u);
    auto occRes = OccupancyMajorantGrid3D::buildFromSdfGrid(sdf, sdf.aabb, 32u);
    REQUIRE(occRes.ok());

    const CameraParams cam = CameraParams::lookAt({0.0f, 0.15f, 2.7f}, {0.0f, -0.05f, 0.0f}, {0.0f, 1.0f, 0.0f}, 45.0f, 1.0f);
    RaymarchSettings vanilla{};
    vanilla.enableEmptySpaceSkipping = false;
    vanilla.enableOverRelaxation = false;
    const auto refSurf = renderDenseSdfCpu(sdf, &occRes.value(), cam, 48u, 48u, vanilla);

    RaymarchSettings accel{};
    accel.enableEmptySpaceSkipping = true;
    accel.enableOverRelaxation = true;
    const auto fastSurf = renderDenseSdfCpu(sdf, &occRes.value(), cam, 48u, 48u, accel);

    REQUIRE(refSurf.totalHits > 200u);
    CHECK(fastSurf.avgStepsPerPixel < refSurf.avgStepsPerPixel * 0.70);

    uint32_t matchedHits = 0u;
    double depthErrSum = 0.0;
    double normalDotSum = 0.0;
    for (size_t i = 0; i < refSurf.hitMask.size(); ++i) {
        if (refSurf.hitMask[i] && fastSurf.hitMask[i]) {
            ++matchedHits;
            depthErrSum += std::abs(refSurf.hitDepth[i] - fastSurf.hitDepth[i]);
            normalDotSum += dot(refSurf.worldNormal[i], fastSurf.worldNormal[i]);
        }
    }
    CHECK(static_cast<double>(matchedHits) / static_cast<double>(refSurf.totalHits) > 0.96);
    CHECK((depthErrSum / std::max(matchedHits, 1u)) < 0.02);
    CHECK((normalDotSum / std::max(matchedHits, 1u)) > 0.97);
}

TEST_CASE("CPU Baking + Neural Raymarch parity (Volumetric Cloud & Surface Arch)") {
    // 1. Volumetric Cloud CPU bake (fast config for CI)
    {
        const DenseVolume3D cloud = generateCumulusCloud(40u, {0.55f, 0.65f, 0.52f}, 1337u);
        BakeOptions opts{};
        opts.preset = QualityPreset::Tiny2x16;
        opts.backend = BakeBackend::Cpu;
        opts.trainSteps = 180u;
        opts.batchSize = 2048u;
        opts.occupancyGridDim = 32u;

        auto bakeRes = bakeVolumeCpu(cloud, opts);
        REQUIRE(bakeRes.ok());
        CHECK(bakeRes.value().report.fieldPsnrDb > 20.0);
        CHECK(bakeRes.value().report.emptyCellPercent > 35.0);
        // Check compression vs a 128^3 FP16 dense reference (16 MiB)
        const double compVs128 = static_cast<double>(128ull * 128ull * 128ull * 4ull * 2ull) /
                                 static_cast<double>(bakeRes.value().report.cynrmBytes);
        CHECK(compVs128 > 50.0);

        auto sessRes = CpuNrmSession::create(bakeRes.value().asset);
        REQUIRE(sessRes.ok());
        const CameraParams cam = CameraParams::lookAt({0.0f, 0.15f, 2.8f}, {0.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, 45.0f, 1.0f);
        RaymarchSettings rs{};
        rs.maxSteps = 20u;
        rs.enableJitter = false;
        const auto gtFrame = renderDenseVolumeCpu(cloud, &bakeRes.value().asset.occupancyGrid, cam, 32u, 32u, rs);
        const auto nnFrame = sessRes.value().renderVolumetric(cam, 32u, 32u, rs);

        const auto q = computeImageQuality(gtFrame.compositedRgb, nnFrame.compositedRgb, 32u, 32u);
        CHECK(q.psnrDb > 22.0);
        CHECK(q.ssim > 0.80);
    }

    // 2. Surface SDF CPU bake
    {
        const DenseVolume3D arch = generateOrganicArchSdf(40u, 7777u);
        BakeOptions opts{};
        opts.preset = QualityPreset::Tiny2x16;
        opts.backend = BakeBackend::Cpu;
        opts.trainSteps = 180u;
        opts.batchSize = 2048u;
        opts.occupancyGridDim = 32u;

        auto bakeRes = bakeVolumeCpu(arch, opts);
        REQUIRE(bakeRes.ok());
        CHECK(bakeRes.value().report.fieldPsnrDb > 24.0);

        auto sessRes = CpuNrmSession::create(bakeRes.value().asset);
        REQUIRE(sessRes.ok());
        const CameraParams cam = CameraParams::lookAt({0.0f, 0.15f, 2.7f}, {0.0f, -0.05f, 0.0f}, {0.0f, 1.0f, 0.0f}, 45.0f, 1.0f);
        RaymarchSettings rs{};
        const auto gtSurf = renderDenseSdfCpu(arch, &bakeRes.value().asset.occupancyGrid, cam, 32u, 32u, rs);
        const auto nnSurf = sessRes.value().renderSurface(cam, 32u, 32u, rs);

        CHECK(nnSurf.totalHits > 100u);
        const double hitRatio = static_cast<double>(nnSurf.totalHits) / static_cast<double>(std::max(gtSurf.totalHits, 1u));
        CHECK(hitRatio > 0.80);
        CHECK(hitRatio < 1.20);
    }
}
