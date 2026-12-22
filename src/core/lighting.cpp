// Copyright (c) 2026 CyNRM Contributors
// SPDX-License-Identifier: MIT

#include "cynrm/core/lighting.hpp"

#include "cynnl/core/thread_pool.hpp"

#include <array>

namespace cynrm {

namespace {

constexpr uint32_t kDim = kLightGridDim;
constexpr float kLast = static_cast<float>(kDim - 1u);

[[nodiscard]] Vec3 nodePosition(uint32_t x, uint32_t y, uint32_t z) noexcept {
    return Vec3{static_cast<float>(x), static_cast<float>(y), static_cast<float>(z)} / kLast;
}

// False when every occupancy cell that touches `u` is empty.
[[nodiscard]] bool mayHoldMatter(const OccupancyMajorantGrid3D& occ, const Vec3& u) noexcept {
    const auto range = [](float v, uint32_t dim) {
        const float g = v * static_cast<float>(dim);
        const int last = static_cast<int>(dim) - 1;
        return std::array<uint32_t, 2>{
            static_cast<uint32_t>(std::clamp(static_cast<int>(std::floor(g - 1e-3f)), 0, last)),
            static_cast<uint32_t>(std::clamp(static_cast<int>(std::floor(g + 1e-3f)), 0, last))};
    };
    const auto rx = range(u.x, occ.dimX());
    const auto ry = range(u.y, occ.dimY());
    const auto rz = range(u.z, occ.dimZ());
    for (uint32_t z = rz[0]; z <= rz[1]; ++z) {
        for (uint32_t y = ry[0]; y <= ry[1]; ++y) {
            for (uint32_t x = rx[0]; x <= rx[1]; ++x) {
                if (!occ.isCellSkippable(x, y, z)) {
                    return true;
                }
            }
        }
    }
    return false;
}

} // namespace

LightGrid buildLightDensity(const DenseVolume3D& vol) {
    LightGrid density(static_cast<size_t>(kDim) * kDim * kDim, 0.0f);
    for (uint32_t z = 0; z < kDim; ++z) {
        for (uint32_t y = 0; y < kDim; ++y) {
            for (uint32_t x = 0; x < kDim; ++x) {
                density[(static_cast<size_t>(z) * kDim + y) * kDim + x] =
                    std::max(0.0f, vol.sampleChannelTrilinear(nodePosition(x, y, z), 0u));
            }
        }
    }
    return density;
}

Result<LightGrid> buildLightDensity(const NrmAsset& asset) {
    if (!asset.valid() || asset.mode != NrmMode::Volumetric) {
        return Status::error(StatusCode::InvalidArgument, "buildLightDensity: not a valid volumetric NrmAsset");
    }
    const auto& net = *asset.network;
    const uint32_t inDim = net.inputDim();
    const uint32_t outDim = net.outputDim();
    LightGrid density(static_cast<size_t>(kDim) * kDim * kDim, 0.0f);
    std::array<Status, kDim> sliceStatus{};

    cynnl::parallelFor(kDim, [&](uint32_t z0, uint32_t z1, uint32_t) {
        auto ws = cynnl::CpuInferWorkspace::create(net, kDim * kDim);
        if (!ws.ok()) {
            sliceStatus[z0] = ws.status();
            return;
        }
        std::vector<uint32_t> nodes;
        std::vector<float> in, out;
        for (uint32_t z = z0; z < z1; ++z) {
            nodes.clear();
            in.clear();
            for (uint32_t y = 0; y < kDim; ++y) {
                for (uint32_t x = 0; x < kDim; ++x) {
                    const Vec3 u = nodePosition(x, y, z);
                    if (!mayHoldMatter(asset.occupancyGrid, u)) {
                        continue;
                    }
                    nodes.push_back((z * kDim + y) * kDim + x);
                    in.insert(in.end(), {u.x, u.y, u.z});
                    if (inDim >= 6u) {
                        in.insert(in.end(), {0.0f, 1.0f, 0.0f}); // the density does not depend on the view
                    }
                }
            }
            if (nodes.empty()) {
                continue;
            }
            out.resize(nodes.size() * outDim);
            sliceStatus[z] = net.infer(in, out, static_cast<uint32_t>(nodes.size()), ws.value());
            for (size_t i = 0; i < nodes.size(); ++i) {
                density[nodes[i]] = std::max(0.0f, out[i * outDim]);
            }
        }
    }, 1u);

    for (const Status& st : sliceStatus) {
        if (!st.ok()) {
            return st;
        }
    }
    return density;
}

LightGrid buildSunDepth(const LightGrid& density, const Aabb& box, const Vec3& sunDir) {
    LightGrid depth(density.size(), 0.0f);
    // Grid cells crossed on each axis per world unit.
    const Vec3 rate = normalize(sunDir) * kLast / maxVec(box.extent(), {1e-8f, 1e-8f, 1e-8f});
    const float fastest = std::max({std::abs(rate.x), std::abs(rate.y), std::abs(rate.z)});

    cynnl::parallelFor(kDim, [&](uint32_t z0, uint32_t z1, uint32_t) {
        const auto toEdge = [](float g, float r) {
            return r > 0.0f ? (kLast - g) / r : (r < 0.0f ? -g / r : 1e30f);
        };
        for (uint32_t z = z0; z < z1; ++z) {
            for (uint32_t y = 0; y < kDim; ++y) {
                for (uint32_t x = 0; x < kDim; ++x) {
                    const Vec3 g{static_cast<float>(x), static_cast<float>(y), static_cast<float>(z)};
                    const float exit = std::min({toEdge(g.x, rate.x), toEdge(g.y, rate.y), toEdge(g.z, rate.z)});
                    const float steps = std::ceil(exit * fastest - 1e-3f); // about one cell each
                    if (steps < 1.0f) {
                        continue;
                    }
                    const float stepLen = exit / steps;
                    float sum = 0.0f;
                    for (float s = 0.5f; s < steps; s += 1.0f) {
                        sum += sampleLightGrid(density, (g + rate * (s * stepLen)) / kLast);
                    }
                    depth[(static_cast<size_t>(z) * kDim + y) * kDim + x] = sum * stepLen;
                }
            }
        }
    }, 1u);
    return depth;
}

float sampleLightGrid(const LightGrid& grid, const Vec3& u) noexcept {
    const Vec3 g = clampVec(u, {0.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 1.0f}) * kLast;
    const uint32_t x = std::min(static_cast<uint32_t>(g.x), kDim - 2u);
    const uint32_t y = std::min(static_cast<uint32_t>(g.y), kDim - 2u);
    const uint32_t z = std::min(static_cast<uint32_t>(g.z), kDim - 2u);
    const float fx = g.x - static_cast<float>(x);
    const float fy = g.y - static_cast<float>(y);
    const float fz = g.z - static_cast<float>(z);
    const float* c = &grid[(static_cast<size_t>(z) * kDim + y) * kDim + x];
    const auto row = [&](size_t o) { return c[o] + (c[o + 1u] - c[o]) * fx; };
    const auto slice = [&](size_t o) { return row(o) + (row(o + kDim) - row(o)) * fy; };
    return slice(0u) + (slice(static_cast<size_t>(kDim) * kDim) - slice(0u)) * fz;
}

} // namespace cynrm
