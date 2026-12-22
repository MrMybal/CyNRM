// Copyright (c) 2026 CyNRM Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynnl/core/types.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <optional>

namespace cynrm {

using cynnl::Result;
using cynnl::Status;
using cynnl::StatusCode;

struct Vec2 {
    float x = 0.0f;
    float y = 0.0f;
};

struct Vec3 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;

    [[nodiscard]] constexpr Vec3 operator+(const Vec3& o) const noexcept { return {x + o.x, y + o.y, z + o.z}; }
    [[nodiscard]] constexpr Vec3 operator-(const Vec3& o) const noexcept { return {x - o.x, y - o.y, z - o.z}; }
    [[nodiscard]] constexpr Vec3 operator*(const Vec3& o) const noexcept { return {x * o.x, y * o.y, z * o.z}; }
    [[nodiscard]] constexpr Vec3 operator/(const Vec3& o) const noexcept { return {x / o.x, y / o.y, z / o.z}; }
    [[nodiscard]] constexpr Vec3 operator*(float s) const noexcept { return {x * s, y * s, z * s}; }
    [[nodiscard]] constexpr Vec3 operator/(float s) const noexcept { return {x / s, y / s, z / s}; }
    [[nodiscard]] constexpr Vec3 operator-() const noexcept { return {-x, -y, -z}; }

    constexpr Vec3& operator+=(const Vec3& o) noexcept { x += o.x; y += o.y; z += o.z; return *this; }
    constexpr Vec3& operator-=(const Vec3& o) noexcept { x -= o.x; y -= o.y; z -= o.z; return *this; }
    constexpr Vec3& operator*=(float s) noexcept { x *= s; y *= s; z *= s; return *this; }
};

[[nodiscard]] inline constexpr Vec3 operator*(float s, const Vec3& v) noexcept { return {s * v.x, s * v.y, s * v.z}; }

struct Vec4 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float w = 0.0f;
};

// Column-major 4x4 matrix (m[col * 4 + row]), matching Vulkan/Slang/GLM conventions.
struct Mat4 {
    std::array<float, 16> m{
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 1.0f
    };
};

[[nodiscard]] inline constexpr float dot(const Vec3& a, const Vec3& b) noexcept {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

[[nodiscard]] inline constexpr Vec3 cross(const Vec3& a, const Vec3& b) noexcept {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    };
}

[[nodiscard]] inline float length(const Vec3& v) noexcept {
    return std::sqrt(dot(v, v));
}

[[nodiscard]] inline Vec3 normalize(const Vec3& v) noexcept {
    const float len = length(v);
    if (len > 1e-8f) {
        return v * (1.0f / len);
    }
    return {0.0f, 1.0f, 0.0f};
}

[[nodiscard]] inline constexpr Vec3 minVec(const Vec3& a, const Vec3& b) noexcept {
    return {std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)};
}

[[nodiscard]] inline constexpr Vec3 maxVec(const Vec3& a, const Vec3& b) noexcept {
    return {std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)};
}

[[nodiscard]] inline constexpr Vec3 clampVec(const Vec3& v, const Vec3& lo, const Vec3& hi) noexcept {
    return maxVec(lo, minVec(v, hi));
}

[[nodiscard]] inline constexpr Vec3 lerp(const Vec3& a, const Vec3& b, float t) noexcept {
    return a * (1.0f - t) + b * t;
}

[[nodiscard]] inline Vec4 mulMat4Vec4(const Mat4& mat, const Vec4& v) noexcept {
    return {
        mat.m[0] * v.x + mat.m[4] * v.y + mat.m[8]  * v.z + mat.m[12] * v.w,
        mat.m[1] * v.x + mat.m[5] * v.y + mat.m[9]  * v.z + mat.m[13] * v.w,
        mat.m[2] * v.x + mat.m[6] * v.y + mat.m[10] * v.z + mat.m[14] * v.w,
        mat.m[3] * v.x + mat.m[7] * v.y + mat.m[11] * v.z + mat.m[15] * v.w
    };
}

struct Aabb {
    Vec3 minBounds{-1.0f, -1.0f, -1.0f};
    Vec3 maxBounds{ 1.0f,  1.0f,  1.0f};

    [[nodiscard]] Vec3 extent() const noexcept { return maxBounds - minBounds; }
    [[nodiscard]] Vec3 center() const noexcept { return (minBounds + maxBounds) * 0.5f; }
    [[nodiscard]] Vec3 worldToNorm(const Vec3& p) const noexcept {
        const Vec3 ext = extent();
        return {
            (p.x - minBounds.x) / std::max(ext.x, 1e-8f),
            (p.y - minBounds.y) / std::max(ext.y, 1e-8f),
            (p.z - minBounds.z) / std::max(ext.z, 1e-8f)
        };
    }
    [[nodiscard]] Vec3 normToWorld(const Vec3& u) const noexcept {
        return minBounds + u * extent();
    }
};

struct Ray {
    Vec3 origin{0.0f, 0.0f, 0.0f};
    Vec3 dir{0.0f, 0.0f, 1.0f}; // unit length

    [[nodiscard]] Vec3 at(float t) const noexcept { return origin + dir * t; }
};

// Slabs ray-AABB intersection. Returns true if the ray intersects [tMin, tMax] of the box.
[[nodiscard]] inline bool intersectRayAabb(const Ray& ray, const Aabb& box,
                                           float tMin, float tMax,
                                           float& outT0, float& outT1) noexcept {
    float t0 = tMin;
    float t1 = tMax;
    const float o[3] = {ray.origin.x, ray.origin.y, ray.origin.z};
    const float d[3] = {ray.dir.x, ray.dir.y, ray.dir.z};
    const float bMin[3] = {box.minBounds.x, box.minBounds.y, box.minBounds.z};
    const float bMax[3] = {box.maxBounds.x, box.maxBounds.y, box.maxBounds.z};

    for (int axis = 0; axis < 3; ++axis) {
        if (std::abs(d[axis]) < 1e-9f) {
            if (o[axis] < bMin[axis] || o[axis] > bMax[axis]) {
                return false;
            }
            continue;
        }
        const float invD = 1.0f / d[axis];
        float ta = (bMin[axis] - o[axis]) * invD;
        float tb = (bMax[axis] - o[axis]) * invD;
        if (ta > tb) {
            std::swap(ta, tb);
        }
        t0 = std::max(t0, ta);
        t1 = std::min(t1, tb);
        if (t0 > t1) {
            return false;
        }
    }
    outT0 = t0;
    outT1 = t1;
    return outT1 > outT0;
}

// ---------------------------------------------------------------------------
// CyNRM Modes, Presets, and Shading Parameters
// ---------------------------------------------------------------------------
enum class NrmMode : uint32_t {
    Volumetric = 0, // Mode 1: NeuralVolumetrics (clouds, smoke, fog, fire)
    Surface    = 1  // Mode 2: NeuralSurfaceRaymarch (accelerated SDF sphere tracing)
};

enum class QualityPreset : uint32_t {
    Tiny2x16     = 0, // HashGrid3D + Tiny MLP 2x16 (ultra fast, ~80-100x compression)
    Balanced2x32 = 1, // HashGrid3D + Balanced MLP 2x32 (default, ~50x compression)
    Ultra3x64    = 2  // HashGrid3D + Ultra MLP 3x64 (high fidelity)
};

[[nodiscard]] constexpr const char* qualityPresetName(QualityPreset p) noexcept {
    switch (p) {
    case QualityPreset::Tiny2x16:     return "Tiny 2x16";
    case QualityPreset::Balanced2x32: return "Balanced 2x32";
    case QualityPreset::Ultra3x64:    return "Ultra 3x64";
    }
    return "Unknown";
}

enum class VolumetricStyle : uint32_t {
    Cloud     = 0, // Scattering + dual-lobe Henyey-Greenstein + Beer-Powder effect
    SmokeFire = 1  // Absorbing/scattering smoke + direct thermal emission
};

struct VolumetricParams {
    VolumetricStyle style = VolumetricStyle::Cloud;
    float densityScale = 12.0f;         // Multiplier mapping network out[0] to extinction sigma (1/worldUnit)
    float radianceScale = 1.0f;         // Multiplier mapping network out[1..3] to scatter/emission RGB
    float emissionStrength = 0.0f;      // Additional direct emission weight (high for fire, 0 for clouds)
    Vec3 albedo{0.96f, 0.97f, 1.0f};    // Single-scattering albedo tint
    float phaseG1 = 0.65f;              // Forward scattering lobe (Henyey-Greenstein)
    float phaseG2 = -0.25f;             // Back-scattering lobe
    float phaseBlend = 0.72f;           // Mix between g1 and g2
    // Light the radiance of the volume was baked with. The baked light cannot change any more: only
    // sunDir still has an effect, on the phase function. To relight the volume, set
    // RaymarchSettings::dynamicLight (bakedLight() gives this light).
    float powderStrength = 0.45f;       // Beer-Powder edge silver-lining strength (clouds)
    Vec3 sunDir{0.57735f, 0.65f, 0.494f};
    Vec3 sunColor{2.4f, 2.25f, 2.0f};
    Vec3 ambientColor{0.32f, 0.40f, 0.56f};
    uint32_t viewDependent = 0;         // 0: 3D pos only, 1: 3D pos + SH2(viewDir)
};

// Light of a volume computed at render time (see RaymarchSettings::dynamicLight and lighting.hpp).
struct VolumetricLight {
    Vec3 sunDir{0.57735f, 0.65f, 0.494f}; // towards the sun, any length
    Vec3 sunColor{2.4f, 2.25f, 2.0f};
    Vec3 ambientColor{0.32f, 0.40f, 0.56f};
    float powderStrength = 0.45f;         // Beer-Powder edge silver-lining strength
};

[[nodiscard]] inline VolumetricLight bakedLight(const VolumetricParams& p) noexcept {
    return {p.sunDir, p.sunColor, p.ambientColor, p.powderStrength};
}

struct SurfaceParams {
    float sdfScale = 2.0f;              // Multiplier mapping network out[0] to world signed distance
    float overRelaxOmega = 1.4f;        // Over-relaxation factor in [1.0, 1.6]
    float hitEpsilon = 1.5e-3f;         // Surface hit threshold in world units
    uint32_t maxSteps = 96;             // Max sphere tracing steps
    uint32_t bisectionSteps = 3;        // Secant / bisection refinement iterations after hit
    float normalEps = 2.5e-3f;          // Tetrahedral finite-difference epsilon for normals
};

struct CameraParams {
    Vec3 origin{0.0f, 0.25f, 3.1f};
    Vec3 forward{0.0f, -0.08f, -0.9968f};
    Vec3 right{1.0f, 0.0f, 0.0f};
    Vec3 up{0.0f, 0.9968f, -0.08f};
    float tanHalfFovY = 0.46630765f;    // tan(25 deg) -> 50 deg vertical FOV
    float aspect = 16.0f / 9.0f;
    float nearPlane = 0.05f;
    float farPlane = 100.0f;
    Mat4 viewProj{};
    Mat4 prevViewProj{};

    [[nodiscard]] static CameraParams lookAt(const Vec3& eye, const Vec3& target,
                                             const Vec3& worldUp, float fovYDeg,
                                             float aspectRatio,
                                             float zNear = 0.05f, float zFar = 100.0f) noexcept;

    [[nodiscard]] Ray generateRay(float uvX, float uvY) const noexcept {
        // uvX, uvY in [0, 1], origin at top-left (y=0 top, y=1 bottom).
        const float ndcX = uvX * 2.0f - 1.0f;
        const float ndcY = 1.0f - uvY * 2.0f;
        const Vec3 dir = normalize(forward + right * (ndcX * tanHalfFovY * aspect) + up * (ndcY * tanHalfFovY));
        return {origin, dir};
    }

    // Distance along ray to a world-space point, projected onto view forward for linear depth.
    [[nodiscard]] float linearDepthOf(const Vec3& worldPos) const noexcept {
        return dot(worldPos - origin, forward);
    }
};

enum class ResolutionScale : uint32_t {
    Full    = 1,
    Half    = 2,
    Quarter = 4
};

struct RaymarchSettings {
    uint32_t maxSteps = 24;             // Mode 1: most network evaluations of one ray (8-24 for real-time)
    // Mode 1 step length: box diagonal / maxSteps, so the cost and the image do not depend on the
    // size of the object or on the unit. Optional bounds in world units (0 = none); they never make
    // a ray exceed maxSteps (see volumetricStepSize).
    float minStepSize = 0.0f;
    float maxStepSize = 0.0f;
    float transmittanceThreshold = 0.005f; // Early transmittance termination
    bool enableEmptySpaceSkipping = true;
    bool enableJitter = true;           // Blue-Noise / IGN temporal jitter
    bool enableOverRelaxation = true;   // Mode 2 over-relaxed sphere tracing
    uint32_t frameIndex = 0;            // Temporal jitter & reprojection frame index
    ResolutionScale resolutionScale = ResolutionScale::Full;
    float temporalBlendAlpha = 0.12f;   // History weight (1 - alpha) during temporal accumulation
    float bilateralDepthSigma = 0.15f;  // Depth-aware bilateral upsample falloff
    float bilateralNormalSigma = 0.25f;
    Vec3 backgroundColor{0.18f, 0.28f, 0.46f}; // Sky gradient base for standalone preview
    Vec3 backgroundHorizon{0.58f, 0.70f, 0.85f};
    // Mode 1: light the volume with this light instead of the baked radiance. Only the density of the
    // volume is used, so baked emission (fire) is not shown. May change every frame. A VkNrmSession
    // must be created with VkNrmSessionCreateInfo::dynamicLighting.
    std::optional<VolumetricLight> dynamicLight;
};

// Mode 1 step length of a ray that crosses the box over `segmentLength` (> 0). maxSteps steps always
// cover the segment. Mirrored by cynrmVolumetricStepSize() in shaders/public/cynrm.slang.
[[nodiscard]] inline float volumetricStepSize(float boxDiagonal, float segmentLength,
                                              const RaymarchSettings& s) noexcept {
    const float budget = static_cast<float>(std::max(s.maxSteps, 1u));
    float step = boxDiagonal / budget;
    if (s.minStepSize > 0.0f) {
        step = std::max(step, s.minStepSize);
    }
    if (s.maxStepSize > 0.0f) {
        step = std::min(step, s.maxStepSize);
    }
    return std::max(step, segmentLength / budget);
}

// Interleaved Gradient Noise (Jimenez 2014) + golden-ratio temporal sequence [0, 1)
[[nodiscard]] inline float interleavedGradientNoise(uint32_t px, uint32_t py, uint32_t frameIndex) noexcept {
    constexpr float kGoldenRatio = 0.6180339887498949f;
    const float fx = static_cast<float>(px);
    const float fy = static_cast<float>(py);
    const float ign = std::fmod(52.9829189f * std::fmod(0.06711056f * fx + 0.00583715f * fy, 1.0f), 1.0f);
    return std::fmod(ign + kGoldenRatio * static_cast<float>(frameIndex & 63u), 1.0f);
}

// Henyey-Greenstein phase function
[[nodiscard]] inline float henyeyGreenstein(float cosTheta, float g) noexcept {
    const float g2 = g * g;
    const float denom = std::max(1.0f + g2 - 2.0f * g * cosTheta, 1e-4f);
    return (1.0f - g2) / (4.0f * 3.14159265358979323846f * denom * std::sqrt(denom));
}

[[nodiscard]] inline float dualLobePhase(float cosTheta, const VolumetricParams& p) noexcept {
    const float p1 = henyeyGreenstein(cosTheta, p.phaseG1);
    const float p2 = henyeyGreenstein(cosTheta, p.phaseG2);
    return p1 * p.phaseBlend + p2 * (1.0f - p.phaseBlend);
}

} // namespace cynrm
