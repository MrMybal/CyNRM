// Copyright (c) 2026 CyNRM Contributors
// SPDX-License-Identifier: MIT

#include "../common/test_assets.hpp"

#include "cynrm/core/lighting.hpp"
#include "cynrm/core/raymarch_cpu.hpp"

#include "cynnl/core/network.hpp" // Rng

#include <algorithm>
#include <cmath>

using namespace cynrm;

namespace {

double sumOf(const VolumetricFrameOutput& f, float Vec4::*channel) {
    double s = 0.0;
    for (const Vec4& p : f.radianceTransmittance) {
        s += p.*channel;
    }
    return s;
}

} // namespace

TEST_CASE("A1: the depth towards the sun is the length of the path through a constant density") {
    const Aabb box{{-1.0f, 0.0f, 2.0f}, {3.0f, 1.0f, 4.0f}};
    const LightGrid density = buildLightDensity(test::constantVolume(box, 0.5f, {}, 1.0f));
    cynnl::Rng rng(1u);
    for (int i = 0; i < 30; ++i) {
        Vec3 sun{rng.nextUniform(-1.0f, 1.0f), rng.nextUniform(-1.0f, 1.0f), rng.nextUniform(-1.0f, 1.0f)};
        if (i % 10 == 0) {
            sun = {0.0f, i % 20 == 0 ? 3.0f : -3.0f, 0.0f};
        }
        const LightGrid depth = buildSunDepth(density, box, sun);
        for (int k = 0; k < 50; ++k) {
            const uint32_t x = rng.nextU32() % kLightGridDim, y = rng.nextU32() % kLightGridDim, z = rng.nextU32() % kLightGridDim;
            const Vec3 u = Vec3{static_cast<float>(x), static_cast<float>(y), static_cast<float>(z)} / static_cast<float>(kLightGridDim - 1u);
            float t0 = 0.0f, t1 = 0.0f;
            const Vec3 inside = box.center() + (box.normToWorld(u) - box.center()) * 0.99999f;
            (void)intersectRayAabb({inside, normalize(sun)}, box, 0.0f, 1e6f, t0, t1);
            CHECK(sampleLightGrid(depth, u) == doctest::Approx(0.5f * t1).epsilon(0.002).scale(1.0));
        }
    }
}

TEST_CASE("A1: the light of the settings lights the volume instead of the baked radiance") {
    const Aabb box = test::cubeBox(1.0f);
    const CameraParams cam = CameraParams::lookAt({0.0f, 0.0f, 3.0f}, {}, {0.0f, 1.0f, 0.0f}, 40.0f, 1.0f);
    constexpr uint32_t W = 24u, H = 24u;
    const auto render = [&](const Vec3& bakedRadiance, const std::optional<VolumetricLight>& light) {
        auto s = CpuNrmSession::create(test::constantAsset(box, 1.0f, bakedRadiance, 1.5f));
        REQUIRE(s.ok());
        RaymarchSettings rs{};
        rs.dynamicLight = light;
        return s.value().renderVolumetric(cam, W, H, rs);
    };
    VolumetricLight light{};
    light.sunDir = {0.3f, 0.5f, 1.0f};
    light.sunColor = {1.0f, 0.5f, 0.25f};
    light.ambientColor = {0.0f, 0.0f, 0.0f};

    const auto ref = render({0.5f, 0.6f, 0.7f}, light);
    CHECK(sumOf(ref, &Vec4::x) > 1.0);
    // The baked radiance plays no part, and the transmittance does not depend on the light.
    CHECK(sumOf(render({3.0f, 0.0f, 0.0f}, light), &Vec4::x) == doctest::Approx(sumOf(ref, &Vec4::x)));
    CHECK(sumOf(render({0.5f, 0.6f, 0.7f}, std::nullopt), &Vec4::w) == doctest::Approx(sumOf(ref, &Vec4::w)));

    VolumetricLight brighter = light;
    brighter.sunColor = light.sunColor * 2.0f;
    CHECK(sumOf(render({}, brighter), &Vec4::x) == doctest::Approx(2.0 * sumOf(ref, &Vec4::x)));

    VolumetricLight ambient = light;
    ambient.ambientColor = {0.0f, 0.0f, 0.5f};
    CHECK(sumOf(render({}, ambient), &Vec4::x) == doctest::Approx(sumOf(ref, &Vec4::x)));
    CHECK(sumOf(render({}, ambient), &Vec4::z) > 1.2 * sumOf(ref, &Vec4::z));

    VolumetricLight powder = light;
    powder.powderStrength = 1.0f;
    CHECK(sumOf(render({}, powder), &Vec4::x) < 0.98 * sumOf(ref, &Vec4::x));

    // Sun from the left: the left half of the image is brighter; the other way round from the right.
    for (const float side : {-1.0f, 1.0f}) {
        VolumetricLight lateral = light;
        lateral.sunDir = {side, 0.0f, 0.0f};
        const auto f = render({}, lateral);
        double left = 0.0, right = 0.0;
        for (uint32_t y = 0; y < H; ++y) {
            for (uint32_t x = 0; x < W; ++x) {
                (x < W / 2u ? left : right) += f.radianceTransmittance[y * W + x].x;
            }
        }
        CHECK((side < 0.0f ? left / right : right / left) > 1.3);
    }
}

TEST_CASE("A1: the baked light computed at render time gives the baked image") {
    const DenseVolume3D cloud = generateCumulusCloud(64u, {0.55f, 0.65f, 0.52f}, 1337u);
    auto occ = OccupancyMajorantGrid3D::buildFromDenseVolume(cloud, 32u);
    REQUIRE(occ.ok());
    const CameraParams cam = CameraParams::lookAt({0.6f, 0.2f, 2.6f}, {}, {0.0f, 1.0f, 0.0f}, 45.0f, 1.0f);
    constexpr uint32_t W = 96u, H = 96u;
    RaymarchSettings s{};
    s.maxSteps = 64u;
    const auto baked = renderDenseVolumeCpu(cloud, &occ.value(), cam, W, H, s);
    s.dynamicLight = bakedLight(cloud.volumetric);
    const auto same = renderDenseVolumeCpu(cloud, &occ.value(), cam, W, H, s);
    const double psnr = computeImageQuality(baked.compositedRgb, same.compositedRgb, W, H).psnrDb;
    s.dynamicLight->sunDir = {-0.55f, 0.1f, -0.52f};
    const auto evening = renderDenseVolumeCpu(cloud, &occ.value(), cam, W, H, s);
    const double moved = computeImageQuality(baked.compositedRgb, evening.compositedRgb, W, H).psnrDb;
    MESSAGE("same light: " << psnr << " dB, sun moved: " << moved << " dB");
    CHECK(psnr > 30.0);
    CHECK(moved < psnr - 6.0);
}
