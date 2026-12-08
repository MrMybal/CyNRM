// Copyright (c) 2026 CyNRM Contributors
// SPDX-License-Identifier: MIT

#include "cynrm/core/format.hpp"

#include "cynnl/core/serializer.hpp"

#include <bit>
#include <cstring>
#include <fstream>
#include <system_error>

namespace cynrm {

static_assert(std::endian::native == std::endian::little,
              "CyNRM .cynrm (de)serialization requires a little-endian host");

namespace {

constexpr char kCynrmMagic[8] = {'C', 'Y', 'N', 'R', 'M', '\0', '\r', '\n'};

struct CynrmMetaPayload {
    uint32_t mode = 0;
    uint32_t preset = 0;
    Aabb aabb{};
    VolumetricParams volumetric{};
    SurfaceParams surface{};
    SourceVolumeMetadata sourceMeta{};
};
static_assert(std::is_trivially_copyable_v<CynrmMetaPayload>, "CynrmMetaPayload must be trivially copyable");

struct SectionBlob {
    char tag[4];
    uint32_t flags = 0;
    std::vector<uint8_t> data;
};

} // namespace

Result<std::vector<uint8_t>> serializeNrmAsset(const NrmAsset& asset, bool compactForInference) {
    if (!asset.valid()) {
        return Status::error(StatusCode::InvalidArgument, "Cannot serialize invalid NrmAsset");
    }

    // 1. META section
    CynrmMetaPayload meta{};
    meta.mode = static_cast<uint32_t>(asset.mode);
    meta.preset = static_cast<uint32_t>(asset.preset);
    meta.aabb = asset.aabb;
    meta.volumetric = asset.volumetric;
    meta.surface = asset.surface;
    meta.sourceMeta = asset.sourceMeta;

    std::vector<uint8_t> metaBytes(sizeof(CynrmMetaPayload));
    std::memcpy(metaBytes.data(), &meta, sizeof(CynrmMetaPayload));

    // 2. OCCG section
    const auto& occHeader = asset.occupancyGrid.header();
    const auto occCells = asset.occupancyGrid.data();
    std::vector<uint8_t> occBytes(sizeof(OccupancyGridHeader) + occCells.size());
    std::memcpy(occBytes.data(), &occHeader, sizeof(OccupancyGridHeader));
    if (!occCells.empty()) {
        std::memcpy(occBytes.data() + sizeof(OccupancyGridHeader), occCells.data(), occCells.size());
    }

    // 3. CYNN section (.cynnl network payload)
    // Note: when compactForInference is true, store only FP16 MLP + EncodingParams (smallest footprint).
    const cynnl::SaveFlags saveFlags = compactForInference
        ? (cynnl::SaveFlags::Fp16Weights | cynnl::SaveFlags::EncodingParams)
        : cynnl::SaveFlags::Default;

    auto netBytesRes = cynnl::serializeNetwork(*asset.network, saveFlags);
    if (!netBytesRes.ok()) {
        return netBytesRes.status();
    }

    std::vector<SectionBlob> sections;
    sections.push_back({{'M', 'E', 'T', 'A'}, 0u, std::move(metaBytes)});
    sections.push_back({{'O', 'C', 'C', 'G'}, 0u, std::move(occBytes)});
    sections.push_back({{'C', 'Y', 'N', 'N'}, static_cast<uint32_t>(saveFlags), std::move(netBytesRes.value())});

    const uint64_t tableOffset = sizeof(CynrmFileHeader);
    const uint64_t tableBytes = sections.size() * sizeof(CynrmSectionEntry);
    uint64_t cursor = cynnl::alignUp64(tableOffset + tableBytes, kCynrmSectionAlignment);

    std::vector<CynrmSectionEntry> entries(sections.size());
    for (size_t i = 0; i < sections.size(); ++i) {
        std::memcpy(entries[i].tag, sections[i].tag, 4);
        entries[i].flags = sections[i].flags;
        entries[i].offset = cursor;
        entries[i].byteSize = sections[i].data.size();
        entries[i].crc32 = cynnl::crc32(sections[i].data);
        entries[i].reserved = 0u;
        cursor = cynnl::alignUp64(cursor + entries[i].byteSize, kCynrmSectionAlignment);
    }

    const uint64_t totalSize = cursor;
    std::vector<uint8_t> out(static_cast<size_t>(totalSize), 0u);

    // Copy section table & payloads
    std::memcpy(out.data() + tableOffset, entries.data(), tableBytes);
    for (size_t i = 0; i < sections.size(); ++i) {
        if (!sections[i].data.empty()) {
            std::memcpy(out.data() + entries[i].offset, sections[i].data.data(), sections[i].data.size());
        }
    }

    // Build header + CRCs
    CynrmFileHeader hdr{};
    std::memcpy(hdr.magic, kCynrmMagic, 8);
    hdr.formatVersion = kCynrmFormatVersion;
    hdr.mode = static_cast<uint32_t>(asset.mode);
    hdr.sectionCount = static_cast<uint32_t>(sections.size());
    hdr.headerSize = sizeof(CynrmFileHeader);
    hdr.totalFileSize = totalSize;
    hdr.payloadCrc32 = cynnl::crc32(std::span<const uint8_t>(out.data() + hdr.headerSize,
                                                             static_cast<size_t>(totalSize - hdr.headerSize)));
    std::memset(hdr.reserved, 0, sizeof(hdr.reserved));
    hdr.headerCrc32 = cynnl::crc32(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(&hdr), 36u));

    std::memcpy(out.data(), &hdr, sizeof(CynrmFileHeader));
    return out;
}

Result<NrmAsset> deserializeNrmAsset(std::span<const uint8_t> bytes) {
    if (bytes.size() < sizeof(CynrmFileHeader)) {
        return Status::error(StatusCode::InvalidFormat, "CyNRM file too small for header");
    }

    CynrmFileHeader hdr{};
    std::memcpy(&hdr, bytes.data(), sizeof(CynrmFileHeader));

    if (std::memcmp(hdr.magic, kCynrmMagic, 8) != 0) {
        return Status::error(StatusCode::InvalidFormat, "Invalid CyNRM magic bytes");
    }
    if (hdr.formatVersion != kCynrmFormatVersion) {
        return Status::error(StatusCode::Unsupported, "Unsupported CyNRM format version");
    }
    if (hdr.headerSize != sizeof(CynrmFileHeader)) {
        return Status::error(StatusCode::InvalidFormat, "Invalid CyNRM headerSize");
    }
    if (hdr.totalFileSize != bytes.size() || hdr.totalFileSize > kCynrmMaxFileSize) {
        return Status::error(StatusCode::InvalidFormat, "CyNRM totalFileSize mismatch");
    }
    if (hdr.mode > 1u || hdr.sectionCount == 0u || hdr.sectionCount > 16u) {
        return Status::error(StatusCode::InvalidFormat, "Invalid CyNRM mode or sectionCount");
    }
    for (uint8_t r : hdr.reserved) {
        if (r != 0u) {
            return Status::error(StatusCode::InvalidFormat, "Non-zero reserved bytes in CyNRM header");
        }
    }

    const uint32_t calcHeaderCrc = cynnl::crc32(bytes.subspan(0, 36));
    if (calcHeaderCrc != hdr.headerCrc32) {
        return Status::error(StatusCode::ChecksumMismatch, "CyNRM header CRC32 mismatch");
    }
    const uint32_t calcPayloadCrc = cynnl::crc32(bytes.subspan(hdr.headerSize));
    if (calcPayloadCrc != hdr.payloadCrc32) {
        return Status::error(StatusCode::ChecksumMismatch, "CyNRM payload CRC32 mismatch");
    }

    const uint64_t tableEnd = sizeof(CynrmFileHeader) + static_cast<uint64_t>(hdr.sectionCount) * sizeof(CynrmSectionEntry);
    if (tableEnd > bytes.size()) {
        return Status::error(StatusCode::InvalidFormat, "CyNRM section table truncated");
    }

    std::span<const uint8_t> metaSpan;
    std::span<const uint8_t> occSpan;
    std::span<const uint8_t> cynnSpan;
    bool hasMeta = false, hasOcc = false, hasCynn = false;

    for (uint32_t i = 0; i < hdr.sectionCount; ++i) {
        CynrmSectionEntry entry{};
        std::memcpy(&entry, bytes.data() + sizeof(CynrmFileHeader) + i * sizeof(CynrmSectionEntry),
                    sizeof(CynrmSectionEntry));

        if (entry.reserved != 0u || entry.offset < tableEnd ||
            (entry.offset % kCynrmSectionAlignment) != 0u ||
            entry.byteSize > bytes.size() || entry.offset > bytes.size() - entry.byteSize) {
            return Status::error(StatusCode::InvalidFormat, "Invalid CyNRM section entry bounds or alignment");
        }

        const auto secData = bytes.subspan(static_cast<size_t>(entry.offset), static_cast<size_t>(entry.byteSize));
        if (cynnl::crc32(secData) != entry.crc32) {
            return Status::error(StatusCode::ChecksumMismatch, "CyNRM section CRC32 mismatch");
        }

        if (std::memcmp(entry.tag, "META", 4) == 0) {
            if (hasMeta) return Status::error(StatusCode::InvalidFormat, "Duplicate META section");
            hasMeta = true;
            metaSpan = secData;
        } else if (std::memcmp(entry.tag, "OCCG", 4) == 0) {
            if (hasOcc) return Status::error(StatusCode::InvalidFormat, "Duplicate OCCG section");
            hasOcc = true;
            occSpan = secData;
        } else if (std::memcmp(entry.tag, "CYNN", 4) == 0) {
            if (hasCynn) return Status::error(StatusCode::InvalidFormat, "Duplicate CYNN section");
            hasCynn = true;
            cynnSpan = secData;
        } else {
            return Status::error(StatusCode::InvalidFormat, "Unknown CyNRM section tag");
        }
    }

    if (!hasMeta || !hasOcc || !hasCynn) {
        return Status::error(StatusCode::InvalidFormat, "Missing required CyNRM sections (META, OCCG, CYNN)");
    }

    // Parse META
    if (metaSpan.size() != sizeof(CynrmMetaPayload)) {
        return Status::error(StatusCode::InvalidFormat, "META section size mismatch");
    }
    CynrmMetaPayload meta{};
    std::memcpy(&meta, metaSpan.data(), sizeof(CynrmMetaPayload));
    if (meta.mode != hdr.mode) {
        return Status::error(StatusCode::InvalidFormat, "META mode disagrees with header mode");
    }

    // Parse OCCG
    if (occSpan.size() < sizeof(OccupancyGridHeader)) {
        return Status::error(StatusCode::InvalidFormat, "OCCG section too small");
    }
    OccupancyGridHeader occHdr{};
    std::memcpy(&occHdr, occSpan.data(), sizeof(OccupancyGridHeader));
    auto occRes = OccupancyMajorantGrid3D::fromRaw(occHdr, occSpan.subspan(sizeof(OccupancyGridHeader)));
    if (!occRes.ok()) {
        return occRes.status();
    }

    // Parse CYNN
    auto netRes = cynnl::deserializeNetwork(cynnSpan);
    if (!netRes.ok()) {
        return netRes.status();
    }

    NrmAsset asset;
    asset.mode = static_cast<NrmMode>(meta.mode);
    asset.preset = static_cast<QualityPreset>(meta.preset);
    asset.aabb = meta.aabb;
    asset.volumetric = meta.volumetric;
    asset.surface = meta.surface;
    asset.sourceMeta = meta.sourceMeta;
    asset.occupancyGrid = std::move(occRes.value());
    asset.network = std::make_shared<cynnl::CpuNetwork>(std::move(netRes.value()));

    if (!asset.valid()) {
        return Status::error(StatusCode::InvalidFormat, "Deserialized NrmAsset failed validation");
    }
    return asset;
}

Status saveNrmAsset(const NrmAsset& asset, const std::filesystem::path& path, bool compactForInference) {
    auto bytesRes = serializeNrmAsset(asset, compactForInference);
    if (!bytesRes.ok()) {
        return bytesRes.status();
    }
    const auto& bytes = bytesRes.value();

    std::error_code ec;
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path(), ec);
    }

    auto tmpPath = path;
    tmpPath += ".tmp";
    {
        std::ofstream ofs(tmpPath, std::ios::binary | std::ios::trunc);
        if (!ofs) {
            return Status::error(StatusCode::IoError, "Failed to open temporary .cynrm file for writing");
        }
        ofs.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        ofs.flush();
        if (!ofs.good()) {
            return Status::error(StatusCode::IoError, "Failed while writing .cynrm file");
        }
    }

    std::filesystem::rename(tmpPath, path, ec);
    if (ec) {
        std::filesystem::remove(path, ec);
        ec.clear();
        std::filesystem::rename(tmpPath, path, ec);
        if (ec) {
            std::filesystem::remove(tmpPath, ec);
            return Status::error(StatusCode::IoError, "Failed to atomically rename .cynrm file");
        }
    }
    return Status::success();
}

Result<NrmAsset> loadNrmAsset(const std::filesystem::path& path) {
    std::error_code ec;
    const auto fileSize = std::filesystem::file_size(path, ec);
    if (ec) {
        return Status::error(StatusCode::IoError, "Failed to stat .cynrm file");
    }
    if (fileSize == 0 || fileSize > kCynrmMaxFileSize) {
        return Status::error(StatusCode::InvalidFormat, "CyNRM file empty or exceeds size limit");
    }

    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        return Status::error(StatusCode::IoError, "Failed to open .cynrm file for reading");
    }
    std::vector<uint8_t> bytes(static_cast<size_t>(fileSize));
    ifs.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(fileSize));
    if (!ifs.good()) {
        return Status::error(StatusCode::IoError, "Failed to read .cynrm file bytes");
    }
    return deserializeNrmAsset(bytes);
}

} // namespace cynrm
