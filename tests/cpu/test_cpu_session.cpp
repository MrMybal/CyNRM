// Copyright (c) 2026 CyNRM Contributors
// SPDX-License-Identifier: MIT

#include "../common/test_assets.hpp"

#include "cynrm/bake/baker.hpp"
#include "cynrm/core/raymarch_cpu.hpp"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <memory>
#include <optional>

using namespace cynrm;

namespace {

constexpr uint32_t W = 16u, H = 12u;

// Place where networks are created one after the other, as an allocator may do when a model is reloaded.
struct Slot {
    alignas(cynnl::CpuNetwork) std::byte bytes[sizeof(cynnl::CpuNetwork)];

    std::shared_ptr<cynnl::CpuNetwork> create(NrmMode mode, std::span<const float> out, QualityPreset preset) {
        auto* net = std::construct_at(reinterpret_cast<cynnl::CpuNetwork*>(bytes),
                                      std::move(*test::constantNetwork(mode, out, preset)));
        return {net, [](cynnl::CpuNetwork* n) { std::destroy_at(n); }};
    }
};

NrmAsset surfaceAsset() {
    // Everything beyond the plane x = 0 is far from the surface: the network alone decides.
    DenseVolume3D sdf = test::constantVolume(test::cubeBox(1.0f), 0.0f, {}, 1.0f);
    sdf.mode = NrmMode::Surface;
    auto occ = OccupancyMajorantGrid3D::buildFromSdfGrid(sdf, sdf.aabb, 16u);
    REQUIRE(occ.ok());
    NrmAsset a;
    a.mode = NrmMode::Surface;
    a.preset = QualityPreset::Tiny2x16;
    a.occupancyGrid = std::move(occ.value());
    return a;
}

CameraParams frontCamera() {
    return CameraParams::lookAt({0.2f, 0.3f, 3.0f}, {0.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, 45.0f,
                                static_cast<float>(W) / static_cast<float>(H));
}

} // namespace

TEST_CASE("B8: a model loaded at the address of the previous one is rendered with its own network") {
    Slot slot;
    const CameraParams cam = frontCamera();

    SUBCASE("volume") {
        NrmAsset asset = test::constantAsset(test::cubeBox(1.0f), 0.8f, {0.9f, 0.1f, 0.1f}, 1.5f);
        const std::array<float, 4> red{0.8f, 0.9f, 0.1f, 0.1f}, blue{0.8f, 0.1f, 0.1f, 0.9f};
        asset.network = slot.create(NrmMode::Volumetric, red, QualityPreset::Tiny2x16);
        (void)CpuNrmSession::create(asset).value().renderVolumetric(cam, W, H);

        asset.network.reset();
        asset.network = slot.create(NrmMode::Volumetric, blue, QualityPreset::Balanced2x32);
        const auto got = CpuNrmSession::create(asset).value().renderVolumetric(cam, W, H);
        asset.network = test::constantNetwork(NrmMode::Volumetric, blue, QualityPreset::Balanced2x32);
        const auto want = CpuNrmSession::create(asset).value().renderVolumetric(cam, W, H);

        REQUIRE(want.radianceTransmittance[(H / 2u) * W + W / 2u].w < 0.9f);
        for (size_t i = 0; i < want.radianceTransmittance.size(); ++i) {
            CHECK(got.radianceTransmittance[i].z == want.radianceTransmittance[i].z);
            CHECK(got.radianceTransmittance[i].w == want.radianceTransmittance[i].w);
        }
    }

    SUBCASE("surface") {
        NrmAsset asset = surfaceAsset();
        const std::array<float, 1> inside{-0.1f}, outside{0.2f};
        asset.network = slot.create(NrmMode::Surface, inside, QualityPreset::Tiny2x16);
        CHECK(CpuNrmSession::create(asset).value().renderSurface(cam, W, H).totalHits > 0u);

        asset.network.reset();
        asset.network = slot.create(NrmMode::Surface, outside, QualityPreset::Balanced2x32);
        const auto got = CpuNrmSession::create(asset).value().renderSurface(cam, W, H);
        CHECK(got.totalHits == 0u);
        CHECK(*std::max_element(got.stepCounts.begin(), got.stepCounts.end()) > 1u);
    }
}

TEST_CASE("B8: a render that cannot evaluate the network says so") {
    const CameraParams cam = frontCamera();
    const NrmAsset volume = test::constantAsset(test::cubeBox(1.0f), 0.8f, {0.9f, 0.1f, 0.1f}, 1.5f);
    const auto volumeSession = CpuNrmSession::create(volume).value();
    CHECK(volumeSession.renderVolumetric(cam, W, H).status.ok());

    // The image keeps its size: a caller that does not look at the status reads an empty image.
    const auto wrongSurface = volumeSession.renderSurface(cam, W, H);
    CHECK(wrongSurface.status.code == StatusCode::InvalidArgument);
    CHECK(wrongSurface.hitMask.size() == size_t{W} * H);
    CHECK(wrongSurface.totalHits == 0u);

    NrmAsset surface = surfaceAsset();
    const std::array<float, 1> outside{0.2f};
    surface.network = test::constantNetwork(NrmMode::Surface, outside);
    const auto surfaceSession = CpuNrmSession::create(surface).value();
    CHECK(surfaceSession.renderSurface(cam, W, H).status.ok());
    const auto wrongVolume = surfaceSession.renderVolumetric(cam, W, H);
    CHECK(wrongVolume.status.code == StatusCode::InvalidArgument);
    CHECK(wrongVolume.radianceTransmittance.size() == size_t{W} * H);

    CHECK(CpuNrmSession{}.renderVolumetric(cam, W, H).status.code == StatusCode::InvalidArgument);
    CHECK(CpuNrmSession{}.renderSurface(cam, W, H).status.code == StatusCode::InvalidArgument);
}

TEST_CASE("B8: a bake whose training fails at every step is an error") {
    DenseVolume3D v = test::constantVolume(test::cubeBox(1.0f), 1.0f, {0.5f, 0.6f, 0.7f}, 1.5f);
    for (size_t i = 1; i < v.data.size(); i += v.channels) {
        v.data[i] = std::numeric_limits<float>::quiet_NaN(); // red channel
    }
    BakeOptions opts{};
    opts.preset = QualityPreset::Tiny2x16;
    opts.trainSteps = 3u;
    opts.batchSize = 64u;
    CHECK_FALSE(bakeVolumeCpu(v, opts).ok());
}
