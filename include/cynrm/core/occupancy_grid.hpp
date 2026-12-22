// Copyright (c) 2026 CyNRM Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynrm/core/types.hpp"

#include <cstdint>
#include <functional>
#include <span>
#include <vector>

namespace cynrm {

// ---------------------------------------------------------------------------
// OccupancyMajorantGrid3D (32^3 = 32 KiB or 64^3 = 256 KiB, 1 byte/voxel)
//
// Conservative empty-space accelerator shared by CPU reference and Vulkan shaders:
//  - Mode 1 (Volumetric): stores an UPPER bound on extinction density sigma_max in each macro-cell
//    (ceil-quantized to [0, 255] with stored maxValueScale). A cell with value 0 is guaranteed
//    empty and skipped instantly by 3D Amanatides-Woo DDA -> 0 false negatives.
//  - Mode 2 (Surface): stores a conservative LOWER bound on positive SDF distance in each
//    macro-cell (floor-quantized to [0, 255] with stored maxValueScale). Value 0 means the cell
//    may intersect or border the surface (enter neural sphere tracing); value > 0 means the cell
//    is strictly outside the surface by at least dequant(q) > 0 and can be skipped safely.
//
// Both modes also carry a skip distance per cell, derived from the cells when the grid is built or
// loaded (it is not stored in .cynrm files): the distance to the nearest non-skippable cell, counted
// in cells along the farthest axis. The traversal uses it to cross empty space in long steps, and it
// is what the Vulkan session uploads.
// ---------------------------------------------------------------------------
struct OccupancyGridHeader {
    uint32_t dimX = 32;
    uint32_t dimY = 32;
    uint32_t dimZ = 32;
    uint32_t mode = 0;           // static_cast<uint32_t>(NrmMode)
    float maxValueScale = 1.0f;  // dequant(q) = (q / 255.0f) * maxValueScale
    uint32_t emptyCellCount = 0; // volumetric: q == 0; surface: q > 0 (skippable cells)
    uint32_t reserved0 = 0;
    uint32_t reserved1 = 0;
};
static_assert(sizeof(OccupancyGridHeader) == 32, "OccupancyGridHeader must be 32 bytes");

struct DenseVolume3D; // forward declaration (procedural.hpp)

class OccupancyMajorantGrid3D {
public:
    OccupancyMajorantGrid3D() = default;

    static Result<OccupancyMajorantGrid3D> buildFromDenseVolume(
        const DenseVolume3D& vol,
        uint32_t gridDim = 32,
        float emptyDensityThreshold = 1e-4f);

    static Result<OccupancyMajorantGrid3D> buildFromSdfGrid(
        const DenseVolume3D& sdfVol,
        const Aabb& aabb,
        uint32_t gridDim = 32,
        float safetyMargin = 0.0f);

    static Result<OccupancyMajorantGrid3D> fromRaw(const OccupancyGridHeader& header,
                                                   std::span<const uint8_t> data);

    [[nodiscard]] bool valid() const noexcept {
        return header_.dimX > 0 && header_.dimY > 0 && header_.dimZ > 0 &&
               cells_.size() == static_cast<size_t>(header_.dimX) * header_.dimY * header_.dimZ;
    }

    [[nodiscard]] const OccupancyGridHeader& header() const noexcept { return header_; }
    [[nodiscard]] NrmMode mode() const noexcept { return static_cast<NrmMode>(header_.mode); }
    [[nodiscard]] uint32_t dimX() const noexcept { return header_.dimX; }
    [[nodiscard]] uint32_t dimY() const noexcept { return header_.dimY; }
    [[nodiscard]] uint32_t dimZ() const noexcept { return header_.dimZ; }
    [[nodiscard]] uint32_t totalCells() const noexcept { return header_.dimX * header_.dimY * header_.dimZ; }
    [[nodiscard]] uint32_t emptyCellCount() const noexcept { return header_.emptyCellCount; }
    [[nodiscard]] float emptyCellFraction() const noexcept {
        return totalCells() > 0 ? static_cast<float>(header_.emptyCellCount) / static_cast<float>(totalCells()) : 0.0f;
    }
    [[nodiscard]] float maxValueScale() const noexcept { return header_.maxValueScale; }
    [[nodiscard]] std::span<const uint8_t> data() const noexcept { return cells_; }
    [[nodiscard]] size_t byteSize() const noexcept { return cells_.size(); }

    [[nodiscard]] uint8_t cellRaw(uint32_t x, uint32_t y, uint32_t z) const noexcept {
        return cells_[(static_cast<size_t>(z) * header_.dimY + y) * header_.dimX + x];
    }

    [[nodiscard]] float cellValue(uint32_t x, uint32_t y, uint32_t z) const noexcept {
        return (static_cast<float>(cellRaw(x, y, z)) / 255.0f) * header_.maxValueScale;
    }

    [[nodiscard]] bool isCellSkippable(uint32_t x, uint32_t y, uint32_t z) const noexcept {
        const uint8_t raw = cellRaw(x, y, z);
        return (mode() == NrmMode::Volumetric) ? (raw == 0u) : (raw > 0u);
    }

    // 0 = not skippable; n > 0 = every cell less than n cells away on all three axes is skippable
    // (255 = at least that far, or nothing to find in the grid).
    [[nodiscard]] uint8_t skipDistance(uint32_t x, uint32_t y, uint32_t z) const noexcept {
        return skipDistances_[(static_cast<size_t>(z) * header_.dimY + y) * header_.dimX + x];
    }
    // Same layout and size as data().
    [[nodiscard]] std::span<const uint8_t> skipDistances() const noexcept { return skipDistances_; }

    // 3D Amanatides-Woo DDA traversal along ray segment [tStart, tEnd] inside `aabb`.
    // Invokes `onOccupiedCell(cx, cy, cz, tCellEnter, tCellExit, cellValue)` ONLY for non-skippable cells.
    // Return false from callback to terminate traversal early (e.g. transmittance < eps or surface hit).
    struct DdaStats {
        uint32_t cellsVisited = 0; // cells the ray went through
        uint32_t cellsSkipped = 0; // those among them that are skippable
        uint32_t gridReads = 0;    // cells looked up: a skip distance n crosses up to n cells per axis at once
    };

    using CellVisitorFn = std::function<bool(uint32_t cx, uint32_t cy, uint32_t cz,
                                             float tEnter, float tExit, float majorant)>;

    DdaStats traverseDda(const Ray& ray, const Aabb& aabb,
                         float tStart, float tEnd,
                         const CellVisitorFn& onActiveCell) const;

private:
    void buildSkipDistances();

    OccupancyGridHeader header_{};
    std::vector<uint8_t> cells_;
    std::vector<uint8_t> skipDistances_;
};

} // namespace cynrm
