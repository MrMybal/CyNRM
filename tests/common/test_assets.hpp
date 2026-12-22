// Copyright (c) 2026 CyNRM Contributors
// SPDX-License-Identifier: MIT
//
// Small assets with a known answer, shared by the CPU and Vulkan tests.

#pragma once

#include "cynrm/core/config.hpp"
#include "cynrm/core/format.hpp"
#include "cynrm/core/procedural.hpp"

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <memory>
#include <span>
#include <vector>

namespace cynrm::test {

// 4^3 volume of constant normalized density and radiance.
inline DenseVolume3D constantVolume(const Aabb& box, float density, const Vec3& radiance, float densityScale) {
    DenseVolume3D v;
    v.mode = NrmMode::Volumetric;
    v.dimX = v.dimY = v.dimZ = 4u;
    v.channels = 4u;
    v.aabb = box;
    v.volumetric.densityScale = densityScale;
    v.data.resize(4u * 4u * 4u * 4u);
    for (size_t i = 0; i < v.data.size(); i += 4u) {
        v.data[i + 0u] = density;
        v.data[i + 1u] = radiance.x;
        v.data[i + 2u] = radiance.y;
        v.data[i + 3u] = radiance.z;
    }
    return v;
}

inline Aabb cubeBox(float half) {
    return {{-half, -half, -half}, {half, half, half}};
}

// Network whose outputs are `values` everywhere: every weight is 0, the last biases are the values.
inline std::shared_ptr<cynnl::CpuNetwork> constantNetwork(NrmMode mode, std::span<const float> values,
                                                          QualityPreset preset = QualityPreset::Tiny2x16) {
    auto res = cynnl::CpuNetwork::create(makeNetworkConfig(mode, preset));
    REQUIRE(res.ok());
    auto net = std::make_shared<cynnl::CpuNetwork>(std::move(res.value()));
    const auto& last = net->mlp().layers().back();
    for (auto* params : {&net->mlpMasterParams(), &net->mlpEmaParams()}) {
        std::fill(params->begin(), params->end(), 0.0f);
        for (size_t c = 0; c < values.size(); ++c) {
            (*params)[last.biasOffset + c] = values[c];
        }
    }
    net->syncDerivedWeights();
    return net;
}

// Asset equal to constantVolume() without any training error.
inline NrmAsset constantAsset(const Aabb& box, float density, const Vec3& radiance, float densityScale) {
    const DenseVolume3D v = constantVolume(box, density, radiance, densityScale);
    auto occ = OccupancyMajorantGrid3D::buildFromDenseVolume(v, 16u);
    REQUIRE(occ.ok());
    NrmAsset a;
    a.mode = NrmMode::Volumetric;
    a.preset = QualityPreset::Tiny2x16;
    a.aabb = box;
    a.volumetric = v.volumetric;
    a.sourceMeta = {v.dimX, v.dimY, v.dimZ, v.channels, v.denseFp16ByteSize()};
    a.occupancyGrid = std::move(occ.value());
    const std::array<float, 4> out{density, radiance.x, radiance.y, radiance.z};
    a.network = constantNetwork(NrmMode::Volumetric, out);
    return a;
}

// Thin vertical bars that go through the whole box: rays leave it close behind them.
inline DenseVolume3D thinBars(uint32_t res) {
    DenseVolume3D v;
    v.mode = NrmMode::Surface;
    v.dimX = v.dimY = v.dimZ = res;
    v.channels = 1u;
    v.surface.sdfScale = 2.0f;
    v.data.resize(static_cast<size_t>(res) * res * res);
    for (uint32_t z = 0; z < res; ++z) {
        for (uint32_t y = 0; y < res; ++y) {
            for (uint32_t x = 0; x < res; ++x) {
                const Vec3 p = v.aabb.normToWorld(Vec3{static_cast<float>(x), static_cast<float>(y), static_cast<float>(z)} /
                                                  static_cast<float>(res - 1u));
                float d = 1e9f;
                for (int i = -3; i <= 3; ++i) {
                    const float dx = p.x - static_cast<float>(i) * 0.25f;
                    const float dz = p.z - static_cast<float>(i) * 0.1f;
                    d = std::min(d, std::sqrt(dx * dx + dz * dz) - 0.08f);
                }
                v.data[(static_cast<size_t>(z) * res + y) * res + x] = d;
            }
        }
    }
    return v;
}

} // namespace cynrm::test
