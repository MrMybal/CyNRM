// Copyright (c) 2026 CyNRM Contributors
// SPDX-License-Identifier: MIT

#include "cynrm/core/occupancy_grid.hpp"
#include "cynrm/core/procedural.hpp"

#include <algorithm>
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
    return grid;
}

OccupancyMajorantGrid3D::DdaStats OccupancyMajorantGrid3D::traverseDda(
    const Ray& ray, const Aabb& aabb,
    float tStart, float tEnd,
    const CellVisitorFn& onActiveCell) const
{
    DdaStats stats{};
    if (!valid() || tEnd <= tStart) {
        return stats;
    }

    const Vec3 ext = aabb.extent();
    const Vec3 dims{static_cast<float>(header_.dimX),
                    static_cast<float>(header_.dimY),
                    static_cast<float>(header_.dimZ)};
    const Vec3 cellSize{ext.x / dims.x, ext.y / dims.y, ext.z / dims.z};

    // Map ray start point into grid space [0, dims]
    const Vec3 pStart = ray.at(tStart);
    const Vec3 gPos{
        (pStart.x - aabb.minBounds.x) / std::max(cellSize.x, 1e-8f),
        (pStart.y - aabb.minBounds.y) / std::max(cellSize.y, 1e-8f),
        (pStart.z - aabb.minBounds.z) / std::max(cellSize.z, 1e-8f)
    };

    int cx = std::clamp(static_cast<int>(std::floor(gPos.x)), 0, static_cast<int>(header_.dimX) - 1);
    int cy = std::clamp(static_cast<int>(std::floor(gPos.y)), 0, static_cast<int>(header_.dimY) - 1);
    int cz = std::clamp(static_cast<int>(std::floor(gPos.z)), 0, static_cast<int>(header_.dimZ) - 1);

    const float inf = std::numeric_limits<float>::infinity();
    auto initAxis = [&](float dirComp, float originComp, float minB, float cSize, int cIdx,
                        int& step, float& tMaxAxis, float& tDeltaAxis) {
        if (dirComp > 1e-9f) {
            step = 1;
            const float nextBoundary = minB + static_cast<float>(cIdx + 1) * cSize;
            tMaxAxis = (nextBoundary - originComp) / dirComp;
            tDeltaAxis = cSize / dirComp;
        } else if (dirComp < -1e-9f) {
            step = -1;
            const float nextBoundary = minB + static_cast<float>(cIdx) * cSize;
            tMaxAxis = (nextBoundary - originComp) / dirComp;
            tDeltaAxis = -cSize / dirComp;
        } else {
            step = 0;
            tMaxAxis = inf;
            tDeltaAxis = inf;
        }
    };

    int stepX = 0, stepY = 0, stepZ = 0;
    float tMaxX = inf, tMaxY = inf, tMaxZ = inf;
    float tDeltaX = inf, tDeltaY = inf, tDeltaZ = inf;
    initAxis(ray.dir.x, ray.origin.x, aabb.minBounds.x, cellSize.x, cx, stepX, tMaxX, tDeltaX);
    initAxis(ray.dir.y, ray.origin.y, aabb.minBounds.y, cellSize.y, cy, stepY, tMaxY, tDeltaY);
    initAxis(ray.dir.z, ray.origin.z, aabb.minBounds.z, cellSize.z, cz, stepZ, tMaxZ, tDeltaZ);

    float tCurr = tStart;
    const uint32_t maxDdaIter = header_.dimX + header_.dimY + header_.dimZ + 8u;

    for (uint32_t iter = 0; iter < maxDdaIter; ++iter) {
        if (cx < 0 || cy < 0 || cz < 0 ||
            cx >= static_cast<int>(header_.dimX) ||
            cy >= static_cast<int>(header_.dimY) ||
            cz >= static_cast<int>(header_.dimZ)) {
            break;
        }

        const float tNext = std::min({tMaxX, tMaxY, tMaxZ, tEnd});
        const float tCellEnter = std::max(tCurr, tStart);
        const float tCellExit = std::min(tNext, tEnd);

        const uint32_t ux = static_cast<uint32_t>(cx);
        const uint32_t uy = static_cast<uint32_t>(cy);
        const uint32_t uz = static_cast<uint32_t>(cz);

        ++stats.cellsVisited;
        if (tCellExit > tCellEnter) {
            if (isCellSkippable(ux, uy, uz)) {
                ++stats.cellsSkipped;
            } else {
                const float val = cellValue(ux, uy, uz);
                if (!onActiveCell(ux, uy, uz, tCellEnter, tCellExit, val)) {
                    break;
                }
            }
        }

        if (tNext >= tEnd - 1e-7f) {
            break;
        }

        tCurr = tNext;
        if (tMaxX <= tMaxY && tMaxX <= tMaxZ) {
            cx += stepX;
            tMaxX += tDeltaX;
        } else if (tMaxY <= tMaxZ) {
            cy += stepY;
            tMaxY += tDeltaY;
        } else {
            cz += stepZ;
            tMaxZ += tDeltaZ;
        }
    }

    return stats;
}

} // namespace cynrm
