// Copyright (c) 2026 CyNRM Contributors
// SPDX-License-Identifier: MIT

#include "../common/test_assets.hpp"

#include "cynrm/bake/baker.hpp"
#include "cynrm/core/raymarch_cpu.hpp"

#include "cynnl/core/serializer.hpp" // crc32

#include <cstddef>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>

using namespace cynrm;

namespace {

constexpr float kNan = std::numeric_limits<float>::quiet_NaN();
constexpr float kInf = std::numeric_limits<float>::infinity();

// META section: mode, preset, box, VolumetricParams, SurfaceParams, source.
constexpr size_t kBox = 8u;
constexpr size_t kVolumetric = kBox + sizeof(Aabb);
constexpr size_t kSurface = kVolumetric + sizeof(VolumetricParams);

// File written by a faulty tool: META is changed, every CRC32 is right.
template <typename T>
std::vector<uint8_t> withMeta(std::vector<uint8_t> bytes, size_t offset, const T& value) {
    CynrmFileHeader hdr{};
    std::memcpy(&hdr, bytes.data(), sizeof(hdr));
    CynrmSectionEntry meta{};
    std::memcpy(&meta, bytes.data() + sizeof(hdr), sizeof(meta));
    REQUIRE(std::memcmp(meta.tag, "META", 4) == 0);
    REQUIRE(offset + sizeof(T) <= meta.byteSize);
    std::memcpy(bytes.data() + meta.offset + offset, &value, sizeof(T));
    meta.crc32 = cynnl::crc32(std::span<const uint8_t>(bytes).subspan(meta.offset, meta.byteSize));
    std::memcpy(bytes.data() + sizeof(hdr), &meta, sizeof(meta));
    hdr.payloadCrc32 = cynnl::crc32(std::span<const uint8_t>(bytes).subspan(sizeof(hdr)));
    hdr.headerCrc32 = cynnl::crc32(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(&hdr), 36u));
    std::memcpy(bytes.data(), &hdr, sizeof(hdr));
    return bytes;
}

NrmAsset surfaceAsset() {
    DenseVolume3D sdf = test::constantVolume(test::cubeBox(1.0f), 1.0f, {}, 1.0f);
    sdf.mode = NrmMode::Surface;
    auto occ = OccupancyMajorantGrid3D::buildFromSdfGrid(sdf, sdf.aabb, 16u);
    REQUIRE(occ.ok());
    NrmAsset a;
    a.mode = NrmMode::Surface;
    a.preset = QualityPreset::Tiny2x16;
    a.occupancyGrid = std::move(occ.value());
    const std::array<float, 1> out{0.5f};
    a.network = test::constantNetwork(NrmMode::Surface, out);
    return a;
}

} // namespace

TEST_CASE("B7: a file whose parameters make no sense is refused with a reason") {
    const NrmAsset vol = test::constantAsset(test::cubeBox(1.0f), 1.0f, {0.5f, 0.6f, 0.7f}, 1.5f);
    const auto volBytes = serializeNrmAsset(vol).value();
    const auto surfBytes = serializeNrmAsset(surfaceAsset()).value();
    const auto refused = [](const std::vector<uint8_t>& bytes) {
        const auto res = deserializeNrmAsset(bytes);
        return !res.ok() && res.status().code == StatusCode::InvalidFormat && res.status().message.size() > 20u;
    };
    // The patch itself keeps a file valid.
    REQUIRE(deserializeNrmAsset(withMeta(volBytes, kBox, vol.aabb)).ok());
    REQUIRE(deserializeNrmAsset(withMeta(surfBytes, kBox, vol.aabb)).ok());

    CHECK(refused(withMeta(volBytes, 4u, 7u))); // preset
    for (const auto& bytes : {volBytes, surfBytes}) {
        CHECK(refused(withMeta(bytes, kBox, Aabb{{kNan, -1.0f, -1.0f}, {1.0f, 1.0f, 1.0f}})));
        CHECK(refused(withMeta(bytes, kBox, Aabb{{-1.0f, -1.0f, -1.0f}, {1.0f, kInf, 1.0f}})));
        CHECK(refused(withMeta(bytes, kBox, Aabb{{-1.0f, 1.0f, -1.0f}, {1.0f, -1.0f, 1.0f}}))); // inverted
        CHECK(refused(withMeta(bytes, kBox, Aabb{{-1.0f, 0.5f, -1.0f}, {1.0f, 0.5f, 1.0f}})));  // flat
    }

    const auto badVolume = [&](auto change) {
        VolumetricParams p = vol.volumetric;
        change(p);
        return refused(withMeta(volBytes, kVolumetric, p));
    };
    CHECK(badVolume([](auto& p) { p.style = static_cast<VolumetricStyle>(9u); }));
    CHECK(badVolume([](auto& p) { p.densityScale = kNan; }));
    CHECK(badVolume([](auto& p) { p.densityScale = -1.0f; }));
    CHECK(badVolume([](auto& p) { p.radianceScale = kInf; }));
    CHECK(badVolume([](auto& p) { p.emissionStrength = kNan; }));
    CHECK(badVolume([](auto& p) { p.albedo.y = kNan; }));
    CHECK(badVolume([](auto& p) { p.phaseG1 = 1.5f; }));
    CHECK(badVolume([](auto& p) { p.phaseG2 = kNan; }));
    CHECK(badVolume([](auto& p) { p.phaseBlend = kNan; }));
    CHECK(badVolume([](auto& p) { p.sunDir.z = kInf; }));
    CHECK(badVolume([](auto& p) { p.ambientColor.x = kNan; }));

    const auto badSurface = [&](auto change) {
        SurfaceParams p{};
        change(p);
        return refused(withMeta(surfBytes, kSurface, p));
    };
    CHECK(badSurface([](auto& p) { p.sdfScale = 0.0f; }));
    CHECK(badSurface([](auto& p) { p.sdfScale = kNan; }));
    CHECK(badSurface([](auto& p) { p.overRelaxOmega = kNan; }));
    CHECK(badSurface([](auto& p) { p.hitEpsilon = -1.0f; }));
    CHECK(badSurface([](auto& p) { p.normalEps = 0.0f; }));
    CHECK(badSurface([](auto& p) { p.maxSteps = 0u; }));
    CHECK(badSurface([](auto& p) { p.maxSteps = 4000000000u; }));
    CHECK(badSurface([](auto& p) { p.bisectionSteps = 100000u; }));

    // The parameters of the other mode do not matter: a volume does not use them.
    SurfaceParams unused{};
    unused.sdfScale = 0.0f;
    CHECK(deserializeNrmAsset(withMeta(volBytes, kSurface, unused)).ok());
}

TEST_CASE("B7: the network of an asset must have the outputs of its mode") {
    NrmAsset vol = test::constantAsset(test::cubeBox(1.0f), 1.0f, {0.5f, 0.6f, 0.7f}, 1.5f);
    REQUIRE(vol.valid());
    CHECK(vol.invalidReason() == nullptr);
    vol.network = surfaceAsset().network; // one output instead of four
    CHECK_FALSE(vol.valid());
    REQUIRE(vol.invalidReason() != nullptr);
    CHECK_FALSE(serializeNrmAsset(vol).ok());
    const auto session = CpuNrmSession::create(vol);
    REQUIRE_FALSE(session.ok());
    CHECK(session.status().message.find(vol.invalidReason()) != std::string::npos);
}

TEST_CASE("B7: a dense volume with an impossible box is refused when loaded and before the bake") {
    DenseVolume3D v = test::constantVolume(test::cubeBox(1.0f), 1.0f, {0.5f, 0.6f, 0.7f}, 1.5f);
    const auto path = std::filesystem::temp_directory_path() / "cynrm_test_box.bin";
    REQUIRE(saveRawVolumeBin(v, path).ok());
    CHECK(loadRawVolumeBin(path).ok());
    {
        std::fstream f(path, std::ios::binary | std::ios::in | std::ios::out);
        f.seekp(24); // first bound
        f.write(reinterpret_cast<const char*>(&kNan), sizeof(float));
    }
    CHECK_FALSE(loadRawVolumeBin(path).ok());
    std::error_code ec;
    std::filesystem::remove(path, ec);

    BakeOptions opts{};
    opts.preset = QualityPreset::Tiny2x16;
    opts.trainSteps = 1u;
    opts.batchSize = 64u;
    CHECK(bakeVolumeCpu(v, opts).ok());
    DenseVolume3D flat = v;
    flat.aabb.maxBounds.y = flat.aabb.minBounds.y;
    CHECK_FALSE(bakeVolumeCpu(flat, opts).ok());
    DenseVolume3D dark = v;
    dark.volumetric.densityScale = kNan;
    CHECK_FALSE(bakeVolumeCpu(dark, opts).ok());
}
