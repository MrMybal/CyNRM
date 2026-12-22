// Copyright (c) 2026 CyNRM Contributors
// SPDX-License-Identifier: MIT

#include "cynrm/core/occupancy_grid.hpp"
#include "cynrm/core/procedural.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace cynrm {

Result<OccupancyMajorantGrid3D> OccupancyMajorantGrid3D::buildFromDenseVolume(
    const DenseVolume3D& vol,
    uint32_t gridDim,
    float emptyDensityThreshold)
{
    if (!vol.valid() || vol.channels < 1u) {
        return Status::error(StatusCode::InvalidArgument, "Invalid dense volume for OccupancyMajorantGrid3D");
    }
    if (gridDim < 4u || gridDim > 128u) {
        return Status::error(StatusCode::InvalidArgument, "OccupancyMajorantGrid3D gridDim must be in [4, 128]");
    }

    const size_t total = static_cast<size_t>(gridDim) * gridDim * gridDim;
    std::vector<float> cellMax(total, 0.0f);
    float globalMax = 0.0f;

    const float scaleX = static_cast<float>(vol.dimX - 1u) / static_cast<float>(gridDim);
    const float scaleY = static_cast<float>(vol.dimY - 1u) / static_cast<float>(gridDim);
    const float scaleZ = static_cast<float>(vol.dimZ - 1u) / static_cast<float>(gridDim);

    for (uint32_t cz = 0; cz < gridDim; ++cz) {
        const int z0 = std::max(0, static_cast<int>(std::floor(static_cast<float>(cz) * scaleZ)));
        const int z1 = std::min(static_cast<int>(vol.dimZ) - 1,
                                static_cast<int>(std::ceil(static_cast<float>(cz + 1u) * scaleZ)));
        for (uint32_t cy = 0; cy < gridDim; ++cy) {
            const int y0 = std::max(0, static_cast<int>(std::floor(static_cast<float>(cy) * scaleY)));
            const int y1 = std::min(static_cast<int>(vol.dimY) - 1,
                                    static_cast<int>(std::ceil(static_cast<float>(cy + 1u) * scaleY)));
            for (uint32_t cx = 0; cx < gridDim; ++cx) {
                const int x0 = std::max(0, static_cast<int>(std::floor(static_cast<float>(cx) * scaleX)));
                const int x1 = std::min(static_cast<int>(vol.dimX) - 1,
                                        static_cast<int>(std::ceil(static_cast<float>(cx + 1u) * scaleX)));

                float m = 0.0f;
                for (int z = z0; z <= z1; ++z) {
                    for (int y = y0; y <= y1; ++y) {
                        for (int x = x0; x <= x1; ++x) {
                            const float d = vol.at(static_cast<uint32_t>(x),
                                                   static_cast<uint32_t>(y),
                                                   static_cast<uint32_t>(z), 0u);
                            if (d > m) {
                                m = d;
                            }
                        }
                    }
                }
                const size_t idx = (static_cast<size_t>(cz) * gridDim + cy) * gridDim + cx;
                cellMax[idx] = m;
                if (m > globalMax) {
                    globalMax = m;
                }
            }
        }
    }

    const float scale = (globalMax > 1e-6f) ? globalMax : 1.0f;
    OccupancyMajorantGrid3D grid;
    grid.header_.dimX = gridDim;
    grid.header_.dimY = gridDim;
    grid.header_.dimZ = gridDim;
    grid.header_.mode = static_cast<uint32_t>(NrmMode::Volumetric);
    grid.header_.maxValueScale = scale;
    grid.cells_.resize(total, 0u);

    uint32_t emptyCount = 0u;
    for (size_t i = 0; i < total; ++i) {
        if (cellMax[i] <= emptyDensityThreshold) {
            grid.cells_[i] = 0u;
            ++emptyCount;
        } else {
            // Conservative upper bound: ceil quantization ensures dequant(q) >= true max density
            const float norm = (cellMax[i] / scale) * 255.0f;
            const int q = std::clamp(static_cast<int>(std::ceil(norm)), 1, 255);
            grid.cells_[i] = static_cast<uint8_t>(q);
        }
    }
    grid.header_.emptyCellCount = emptyCount;
    grid.buildSkipDistances();
    return grid;
}

Result<OccupancyMajorantGrid3D> OccupancyMajorantGrid3D::buildFromSdfGrid(
    const DenseVolume3D& sdfVol,
    const Aabb& aabb,
    uint32_t gridDim,
    float safetyMargin)
{
    if (!sdfVol.valid() || sdfVol.channels < 1u) {
        return Status::error(StatusCode::InvalidArgument, "Invalid SDF volume for OccupancyMajorantGrid3D");
    }
    if (gridDim < 4u || gridDim > 128u) {
        return Status::error(StatusCode::InvalidArgument, "OccupancyMajorantGrid3D gridDim must be in [4, 128]");
    }

    const size_t total = static_cast<size_t>(gridDim) * gridDim * gridDim;
    std::vector<float> cellMinDist(total, 0.0f);
    float globalMaxDist = 0.0f;

    const Vec3 ext = aabb.extent();
    const Vec3 srcVoxelSize{
        ext.x / static_cast<float>(sdfVol.dimX),
        ext.y / static_cast<float>(sdfVol.dimY),
        ext.z / static_cast<float>(sdfVol.dimZ)
    };
    // Exact trilinear support [floor(c * (dim-1)/G) .. ceil((c+1) * (dim-1)/G)] covers all 8 corners.
    const float margin = 0.15f * length(srcVoxelSize) + std::max(0.0f, safetyMargin);

    const float scaleX = static_cast<float>(sdfVol.dimX - 1u) / static_cast<float>(gridDim);
    const float scaleY = static_cast<float>(sdfVol.dimY - 1u) / static_cast<float>(gridDim);
    const float scaleZ = static_cast<float>(sdfVol.dimZ - 1u) / static_cast<float>(gridDim);

    for (uint32_t cz = 0; cz < gridDim; ++cz) {
        const int z0 = std::max(0, static_cast<int>(std::floor(static_cast<float>(cz) * scaleZ)));
        const int z1 = std::min(static_cast<int>(sdfVol.dimZ) - 1,
                                static_cast<int>(std::ceil(static_cast<float>(cz + 1u) * scaleZ)));
        for (uint32_t cy = 0; cy < gridDim; ++cy) {
            const int y0 = std::max(0, static_cast<int>(std::floor(static_cast<float>(cy) * scaleY)));
            const int y1 = std::min(static_cast<int>(sdfVol.dimY) - 1,
                                    static_cast<int>(std::ceil(static_cast<float>(cy + 1u) * scaleY)));
            for (uint32_t cx = 0; cx < gridDim; ++cx) {
                const int x0 = std::max(0, static_cast<int>(std::floor(static_cast<float>(cx) * scaleX)));
                const int x1 = std::min(static_cast<int>(sdfVol.dimX) - 1,
                                        static_cast<int>(std::ceil(static_cast<float>(cx + 1u) * scaleX)));

                float minD = std::numeric_limits<float>::infinity();
                for (int z = z0; z <= z1; ++z) {
                    for (int y = y0; y <= y1; ++y) {
                        for (int x = x0; x <= x1; ++x) {
                            const float d = sdfVol.at(static_cast<uint32_t>(x),
                                                      static_cast<uint32_t>(y),
                                                      static_cast<uint32_t>(z), 0u);
                            if (d < minD) {
                                minD = d;
                            }
                        }
                    }
                }
                const float conservative = std::max(0.0f, minD - margin);
                const size_t idx = (static_cast<size_t>(cz) * gridDim + cy) * gridDim + cx;
                cellMinDist[idx] = conservative;
                if (conservative > globalMaxDist) {
                    globalMaxDist = conservative;
                }
            }
        }
    }

    const float scale = (globalMaxDist > 1e-6f) ? globalMaxDist : 1.0f;
    OccupancyMajorantGrid3D grid;
    grid.header_.dimX = gridDim;
    grid.header_.dimY = gridDim;
    grid.header_.dimZ = gridDim;
    grid.header_.mode = static_cast<uint32_t>(NrmMode::Surface);
    grid.header_.maxValueScale = scale;
    grid.cells_.resize(total, 0u);

    uint32_t skippableCount = 0u;
    for (size_t i = 0; i < total; ++i) {
        // Conservative lower bound: floor quantization ensures dequant(q) <= true min distance
        const float norm = (cellMinDist[i] / scale) * 255.0f;
        const int q = std::clamp(static_cast<int>(std::floor(norm)), 0, 255);
        grid.cells_[i] = static_cast<uint8_t>(q);
        if (q > 0) {
            ++skippableCount;
        }
    }
    grid.header_.emptyCellCount = skippableCount;
    grid.buildSkipDistances();
    return grid;
}

Result<OccupancyMajorantGrid3D> OccupancyMajorantGrid3D::fromRaw(const OccupancyGridHeader& header,
                                                                 std::span<const uint8_t> data)
{
    if (header.dimX == 0 || header.dimY == 0 || header.dimZ == 0 ||
        header.dimX > 256 || header.dimY > 256 || header.dimZ > 256) {
        return Status::error(StatusCode::InvalidFormat, "Invalid OccupancyGridHeader dimensions");
    }
    if (header.mode > 1u || !std::isfinite(header.maxValueScale) || header.maxValueScale <= 0.0f) {
        return Status::error(StatusCode::InvalidFormat, "Invalid OccupancyGridHeader mode or scale");
    }
    const uint64_t expected = static_cast<uint64_t>(header.dimX) * header.dimY * header.dimZ;
    if (data.size() != expected) {
        return Status::error(StatusCode::InvalidFormat, "OccupancyGrid data size mismatch");
    }

    OccupancyMajorantGrid3D grid;
    grid.header_ = header;
    grid.cells_.assign(data.begin(), data.end());
    grid.buildSkipDistances();
    return grid;
}

// Two raster passes over the 26 neighbours give the exact distance for this metric (largest of the
// three axis distances). A border of far cells stands for the outside of the grid: nothing to find there.
void OccupancyMajorantGrid3D::buildSkipDistances() {
    const size_t dx = header_.dimX, dy = header_.dimY, dz = header_.dimZ;
    const size_t rowPitch = dx + 2u;
    const size_t slicePitch = rowPitch * (dy + 2u);
    std::vector<uint8_t> dist(slicePitch * (dz + 2u), 255u);

    const auto rowMin = [](const uint8_t* p) { return std::min({p[-1], p[0], p[1]}); };
    const auto relax = [](uint8_t& d, uint8_t nearest) {
        if (nearest < d) {
            d = static_cast<uint8_t>(std::min<int>(d, nearest + 1));
        }
    };

    for (size_t z = 0; z < dz; ++z) {
        for (size_t y = 0; y < dy; ++y) {
            uint8_t* row = dist.data() + (z + 1u) * slicePitch + (y + 1u) * rowPitch + 1u;
            for (size_t x = 0; x < dx; ++x) {
                uint8_t* d = row + x;
                if (!isCellSkippable(static_cast<uint32_t>(x), static_cast<uint32_t>(y), static_cast<uint32_t>(z))) {
                    *d = 0u;
                    continue;
                }
                const uint8_t* below = d - slicePitch;
                relax(*d, std::min({d[-1], rowMin(d - rowPitch), rowMin(below - rowPitch), rowMin(below),
                                    rowMin(below + rowPitch)}));
            }
        }
    }
    skipDistances_.resize(cells_.size());
    for (size_t z = dz; z-- > 0u;) {
        for (size_t y = dy; y-- > 0u;) {
            uint8_t* row = dist.data() + (z + 1u) * slicePitch + (y + 1u) * rowPitch + 1u;
            for (size_t x = dx; x-- > 0u;) {
                uint8_t* d = row + x;
                const uint8_t* above = d + slicePitch;
                relax(*d, std::min({d[1], rowMin(d + rowPitch), rowMin(above - rowPitch), rowMin(above),
                                    rowMin(above + rowPitch)}));
                skipDistances_[(z * dy + y) * dx + x] = *d;
            }
        }
    }
}

// Mirrored by CynrmDda in shaders/public/cynrm.slang.
OccupancyMajorantGrid3D::DdaStats OccupancyMajorantGrid3D::traverseDda(
    const Ray& ray, const Aabb& aabb,
    float tStart, float tEnd,
    const CellVisitorFn& onActiveCell) const
{
    DdaStats stats{};
    if (!valid() || tEnd <= tStart) {
        return stats;
    }

    // Finite, so that 0 * kNever stays 0 for the axes the ray does not move along.
    constexpr float kNever = 1e30f;
    const std::array<int, 3> dims{static_cast<int>(header_.dimX), static_cast<int>(header_.dimY),
                                  static_cast<int>(header_.dimZ)};
    const Vec3 ext = aabb.extent();
    const Vec3 pStart = ray.at(tStart);
    const std::array<float, 3> boxMin{aabb.minBounds.x, aabb.minBounds.y, aabb.minBounds.z};
    const std::array<float, 3> extent{ext.x, ext.y, ext.z};
    const std::array<float, 3> origin{ray.origin.x, ray.origin.y, ray.origin.z};
    const std::array<float, 3> dir{ray.dir.x, ray.dir.y, ray.dir.z};
    const std::array<float, 3> start{pStart.x, pStart.y, pStart.z};

    std::array<int, 3> cell{};
    std::array<int, 3> step{};
    std::array<float, 3> tMax{kNever, kNever, kNever};
    std::array<float, 3> tDelta{kNever, kNever, kNever};
    for (size_t a = 0; a < 3u; ++a) {
        const float cellSize = extent[a] / static_cast<float>(dims[a]);
        const float g = (start[a] - boxMin[a]) / std::max(cellSize, 1e-8f);
        cell[a] = std::clamp(static_cast<int>(std::floor(g)), 0, dims[a] - 1);
        if (std::abs(dir[a]) > 1e-9f) {
            step[a] = dir[a] > 0.0f ? 1 : -1;
            const float boundary = boxMin[a] + static_cast<float>(cell[a] + (step[a] > 0 ? 1 : 0)) * cellSize;
            tMax[a] = (boundary - origin[a]) / dir[a];
            tDelta[a] = cellSize / std::abs(dir[a]);
        }
    }

    float tCurr = tStart;
    const uint32_t maxDdaIter = header_.dimX + header_.dimY + header_.dimZ + 8u;
    for (uint32_t iter = 0; iter < maxDdaIter; ++iter) {
        if (cell[0] < 0 || cell[1] < 0 || cell[2] < 0 ||
            cell[0] >= dims[0] || cell[1] >= dims[1] || cell[2] >= dims[2]) {
            break;
        }
        const uint32_t ux = static_cast<uint32_t>(cell[0]);
        const uint32_t uy = static_cast<uint32_t>(cell[1]);
        const uint32_t uz = static_cast<uint32_t>(cell[2]);
        ++stats.gridReads;

        // The cells less than `reach` cells away are all skippable: leave them in one step.
        const uint32_t skip = skipDistance(ux, uy, uz);
        const int reach = static_cast<int>(std::max(skip, 1u));
        const float ahead = static_cast<float>(reach - 1);
        const float tExit = std::min({tMax[0] + ahead * tDelta[0], tMax[1] + ahead * tDelta[1],
                                      tMax[2] + ahead * tDelta[2]});
        const float tNext = std::min(tExit, tEnd);
        const bool last = tNext >= tEnd - 1e-7f;

        uint32_t crossed = last ? 1u : 0u;
        for (size_t a = 0; a < 3u; ++a) {
            const float boundaries = (tNext - tMax[a]) / tDelta[a];
            const int k = last ? std::clamp(static_cast<int>(std::ceil(boundaries)), 0, reach - 1)
                               : std::clamp(static_cast<int>(std::floor(boundaries)) + 1, 0, reach);
            cell[a] += step[a] * k;
            tMax[a] += static_cast<float>(k) * tDelta[a];
            crossed += static_cast<uint32_t>(k);
        }

        if (skip > 0u) {
            stats.cellsVisited += crossed;
            stats.cellsSkipped += crossed;
        } else {
            ++stats.cellsVisited;
            if (tNext > tCurr && !onActiveCell(ux, uy, uz, tCurr, tNext, cellValue(ux, uy, uz))) {
                break;
            }
        }
        if (last) {
            break;
        }
        tCurr = std::max(tCurr, tNext);
    }

    return stats;
}

} // namespace cynrm
