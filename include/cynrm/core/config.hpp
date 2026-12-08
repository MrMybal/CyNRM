// Copyright (c) 2026 CyNRM Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynnl/core/config.hpp"
#include "cynrm/core/types.hpp"

namespace cynrm {

// Builds a CyNNL 0.4.0 NetworkConfig for a CyNRM mode and quality preset.
// - Volumetric: HashGrid3D(p) (+ optional SH2(viewDir)) -> Tiny/Balanced/Ultra MLP -> 4 outputs
//   (density, scatter/emit RGB).
// - Surface:    HashGrid3D(p) -> Tiny/Balanced/Ultra MLP -> 1 output (normalized SDF).
[[nodiscard]] cynnl::NetworkConfig makeNetworkConfig(NrmMode mode,
                                                     QualityPreset preset,
                                                     bool viewDependent = false,
                                                     uint64_t seed = 42ull);

} // namespace cynrm
