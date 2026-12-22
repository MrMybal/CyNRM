// Copyright (c) 2026 CyNRM Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynnl/core/network.hpp"
#include "cynrm/core/occupancy_grid.hpp"
#include "cynrm/core/types.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <vector>

namespace cynrm {

inline constexpr uint32_t kCynrmFormatVersion = 1u;
inline constexpr uint64_t kCynrmSectionAlignment = 64ull;
inline constexpr uint64_t kCynrmMaxFileSize = 1ull << 30; // 1 GiB safety cap

struct CynrmFileHeader {
    char magic[8];          // "CYNRM\0\r\n"
    uint32_t formatVersion; // 1
    uint32_t mode;          // NrmMode
    uint32_t sectionCount;  // 3: META, OCCG, CYNN
    uint32_t headerSize;    // 64
    uint64_t totalFileSize;
    uint32_t payloadCrc32;  // IEEE 802.3 CRC32 over [headerSize .. totalFileSize)
    uint32_t headerCrc32;   // IEEE 802.3 CRC32 over [0 .. 36)
    uint8_t reserved[24];
};
static_assert(sizeof(CynrmFileHeader) == 64, "CynrmFileHeader must be 64 bytes");

struct CynrmSectionEntry {
    char tag[4];            // "META", "OCCG", "CYNN"
    uint32_t flags;
    uint64_t offset;        // 64-byte aligned
    uint64_t byteSize;
    uint32_t crc32;
    uint32_t reserved;
};
static_assert(sizeof(CynrmSectionEntry) == 32, "CynrmSectionEntry must be 32 bytes");

struct SourceVolumeMetadata {
    uint32_t dimX = 0;
    uint32_t dimY = 0;
    uint32_t dimZ = 0;
    uint32_t channels = 4;
    uint64_t denseFp16Bytes = 0;
};

// Why a volume cannot be rendered with this box and the parameters of its mode (nullptr: it can).
// The parameters of the other mode are not read.
[[nodiscard]] const char* invalidParametersReason(NrmMode mode, const Aabb& aabb,
                                                  const VolumetricParams& volumetric,
                                                  const SurfaceParams& surface) noexcept;

struct NrmAsset {
    NrmMode mode = NrmMode::Volumetric;
    QualityPreset preset = QualityPreset::Balanced2x32;
    Aabb aabb{};
    VolumetricParams volumetric{};
    SurfaceParams surface{};
    SourceVolumeMetadata sourceMeta{};
    OccupancyMajorantGrid3D occupancyGrid;
    std::shared_ptr<cynnl::CpuNetwork> network;

    // Checked: the parameters above, the grid, and the inputs and outputs of the network for this mode.
    [[nodiscard]] bool valid() const noexcept { return invalidReason() == nullptr; }
    [[nodiscard]] const char* invalidReason() const noexcept; // nullptr when valid
};

// Serializes an NrmAsset to a self-contained .cynrm byte image (versioned, IEEE CRC32 protected).
// If `compactForInference` is true, embeds compact FP16 MLP + EncodingParams (ideal for 50-100x compression).
[[nodiscard]] Result<std::vector<uint8_t>> serializeNrmAsset(const NrmAsset& asset,
                                                             bool compactForInference = true);

// Parses and validates a .cynrm byte image. Rejects corrupt magic, version, CRC32, bounds, or sections.
[[nodiscard]] Result<NrmAsset> deserializeNrmAsset(std::span<const uint8_t> bytes);

// Atomic file save (<path>.tmp -> rename) and bounded file load.
[[nodiscard]] Status saveNrmAsset(const NrmAsset& asset,
                                  const std::filesystem::path& path,
                                  bool compactForInference = true);
[[nodiscard]] Result<NrmAsset> loadNrmAsset(const std::filesystem::path& path);

} // namespace cynrm
