// Copyright (c) 2026 CyNRM Contributors
// SPDX-License-Identifier: MIT

#include "cynrm/core/procedural.hpp"

#include "cynnl/core/thread_pool.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>

namespace cynrm {

namespace {

[[nodiscard]] inline uint32_t hash3(int x, int y, int z, uint32_t seed) noexcept {
    uint32_t h = static_cast<uint32_t>(x) * 374761393u
               ^ static_cast<uint32_t>(y) * 668265263u
               ^ static_cast<uint32_t>(z) * 2147483647u
               ^ (seed * 1597334677u);
    h = (h ^ (h >> 13u)) * 1274126177u;
    return h ^ (h >> 16u);
}

[[nodiscard]] inline float hashFloat01(int x, int y, int z, uint32_t seed) noexcept {
    return static_cast<float>(hash3(x, y, z, seed) & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

[[nodiscard]] inline float smoothstep(float e0, float e1, float x) noexcept {
    const float denom = e1 - e0;
    if (std::abs(denom) < 1e-6f) {
        return (x >= e0) ? 1.0f : 0.0f;
    }
    const float t = std::clamp((x - e0) / denom, 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

// 3D value noise with quintic fade
[[nodiscard]] float valueNoise3D(const Vec3& p, uint32_t seed) noexcept {
    const int ix = static_cast<int>(std::floor(p.x));
    const int iy = static_cast<int>(std::floor(p.y));
    const int iz = static_cast<int>(std::floor(p.z));
    const float fx = p.x - static_cast<float>(ix);
    const float fy = p.y - static_cast<float>(iy);
    const float fz = p.z - static_cast<float>(iz);

    auto fade = [](float t) noexcept { return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f); };
    const float ux = fade(fx);
    const float uy = fade(fy);
    const float uz = fade(fz);

    auto l = [](float a, float b, float t) noexcept { return a + (b - a) * t; };

    const float c000 = hashFloat01(ix,     iy,     iz,     seed);
    const float c100 = hashFloat01(ix + 1, iy,     iz,     seed);
    const float c010 = hashFloat01(ix,     iy + 1, iz,     seed);
    const float c110 = hashFloat01(ix + 1, iy + 1, iz,     seed);
    const float c001 = hashFloat01(ix,     iy,     iz + 1, seed);
    const float c101 = hashFloat01(ix + 1, iy,     iz + 1, seed);
    const float c011 = hashFloat01(ix,     iy + 1, iz + 1, seed);
    const float c111 = hashFloat01(ix + 1, iy + 1, iz + 1, seed);

    const float x00 = l(c000, c100, ux);
    const float x10 = l(c010, c110, ux);
    const float x01 = l(c001, c101, ux);
    const float x11 = l(c011, c111, ux);
    const float y0 = l(x00, x10, uy);
    const float y1 = l(x01, x11, uy);
    return l(y0, y1, uz);
}

[[nodiscard]] float fbm3D(Vec3 p, uint32_t octaves, uint32_t seed) noexcept {
    float sum = 0.0f;
    float amp = 0.5f;
    float norm = 0.0f;
    for (uint32_t i = 0; i < octaves; ++i) {
        sum += amp * valueNoise3D(p, seed + i * 1013u);
        norm += amp;
        p = p * 2.03f + Vec3{17.1f, 31.7f, 11.3f};
        amp *= 0.5f;
    }
    return sum / std::max(norm, 1e-6f);
}

// 3D inverted Worley cellular billow noise (1 = cell center puff, 0 = cell edge)
[[nodiscard]] float worleyBillow3D(const Vec3& p, uint32_t seed) noexcept {
    const int ix = static_cast<int>(std::floor(p.x));
    const int iy = static_cast<int>(std::floor(p.y));
    const int iz = static_cast<int>(std::floor(p.z));

    float minDistSq = 10.0f;
    for (int dz = -1; dz <= 1; ++dz) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                const int cx = ix + dx;
                const int cy = iy + dy;
                const int cz = iz + dz;
                const Vec3 feature{
                    static_cast<float>(cx) + hashFloat01(cx, cy, cz, seed),
                    static_cast<float>(cy) + hashFloat01(cx, cy, cz, seed + 7919u),
                    static_cast<float>(cz) + hashFloat01(cx, cy, cz, seed + 15485863u)
                };
                const Vec3 diff = feature - p;
                const float d2 = dot(diff, diff);
                if (d2 < minDistSq) {
                    minDistSq = d2;
                }
            }
        }
    }
    return 1.0f - std::clamp(std::sqrt(minDistSq), 0.0f, 1.0f);
}

[[nodiscard]] float smin(float a, float b, float k) noexcept {
    const float h = std::clamp(0.5f + 0.5f * (b - a) / std::max(k, 1e-6f), 0.0f, 1.0f);
    return b * (1.0f - h) + a * h - k * h * (1.0f - h);
}

[[nodiscard]] float sdCapsule(const Vec3& p, const Vec3& a, const Vec3& b, float r) noexcept {
    const Vec3 pa = p - a;
    const Vec3 ba = b - a;
    const float h = std::clamp(dot(pa, ba) / std::max(dot(ba, ba), 1e-6f), 0.0f, 1.0f);
    return length(pa - ba * h) - r;
}

[[nodiscard]] float sdTorusXY(const Vec3& p, float majorR, float minorR) noexcept {
    const float qx = std::sqrt(p.x * p.x + p.y * p.y) - majorR;
    return std::sqrt(qx * qx + p.z * p.z) - minorR;
}

[[nodiscard]] float sdRoundBox(const Vec3& p, const Vec3& b, float r) noexcept {
    const Vec3 q{std::abs(p.x) - b.x, std::abs(p.y) - b.y, std::abs(p.z) - b.z};
    const Vec3 qMax{std::max(q.x, 0.0f), std::max(q.y, 0.0f), std::max(q.z, 0.0f)};
    return length(qMax) + std::min(std::max({q.x, q.y, q.z}), 0.0f) - r;
}

struct RawVolumeHeader {
    char magic[4]; // "CYV3"
    uint32_t dimX;
    uint32_t dimY;
    uint32_t dimZ;
    uint32_t channels;
    uint32_t mode;
    float minB[3];
    float maxB[3];
};

} // namespace

void DenseVolume3D::sampleTrilinear(const Vec3& u, float* outChannels) const noexcept {
    const float fx = std::clamp(u.x, 0.0f, 1.0f) * static_cast<float>(dimX - 1u);
    const float fy = std::clamp(u.y, 0.0f, 1.0f) * static_cast<float>(dimY - 1u);
    const float fz = std::clamp(u.z, 0.0f, 1.0f) * static_cast<float>(dimZ - 1u);

    const uint32_t x0 = static_cast<uint32_t>(std::floor(fx));
    const uint32_t y0 = static_cast<uint32_t>(std::floor(fy));
    const uint32_t z0 = static_cast<uint32_t>(std::floor(fz));
    const uint32_t x1 = std::min(x0 + 1u, dimX - 1u);
    const uint32_t y1 = std::min(y0 + 1u, dimY - 1u);
    const uint32_t z1 = std::min(z0 + 1u, dimZ - 1u);

    const float tx = fx - static_cast<float>(x0);
    const float ty = fy - static_cast<float>(y0);
    const float tz = fz - static_cast<float>(z0);

    const size_t strideY = static_cast<size_t>(dimX) * channels;
    const size_t strideZ = static_cast<size_t>(dimY) * strideY;

    const float* p000 = &data[z0 * strideZ + y0 * strideY + x0 * channels];
    const float* p100 = &data[z0 * strideZ + y0 * strideY + x1 * channels];
    const float* p010 = &data[z0 * strideZ + y1 * strideY + x0 * channels];
    const float* p110 = &data[z0 * strideZ + y1 * strideY + x1 * channels];
    const float* p001 = &data[z1 * strideZ + y0 * strideY + x0 * channels];
    const float* p101 = &data[z1 * strideZ + y0 * strideY + x1 * channels];
    const float* p011 = &data[z1 * strideZ + y1 * strideY + x0 * channels];
    const float* p111 = &data[z1 * strideZ + y1 * strideY + x1 * channels];

    for (uint32_t c = 0; c < channels; ++c) {
        const float c00 = p000[c] + (p100[c] - p000[c]) * tx;
        const float c10 = p010[c] + (p110[c] - p010[c]) * tx;
        const float c01 = p001[c] + (p101[c] - p001[c]) * tx;
        const float c11 = p011[c] + (p111[c] - p011[c]) * tx;
        const float c0 = c00 + (c10 - c00) * ty;
        const float c1 = c01 + (c11 - c01) * ty;
        outChannels[c] = c0 + (c1 - c0) * tz;
    }
}

float DenseVolume3D::sampleChannelTrilinear(const Vec3& u, uint32_t c) const noexcept {
    float tmp[8] = {};
    sampleTrilinear(u, tmp);
    return (c < channels && c < 8u) ? tmp[c] : 0.0f;
}

DenseVolume3D generateCumulusCloud(uint32_t resolution, const Vec3& sunDirIn, uint32_t seed) {
    DenseVolume3D vol;
    vol.mode = NrmMode::Volumetric;
    vol.dimX = resolution;
    vol.dimY = resolution;
    vol.dimZ = resolution;
    vol.channels = 4u;
    vol.aabb = {{-1.0f, -1.0f, -1.0f}, {1.0f, 1.0f, 1.0f}};
    vol.volumetric.style = VolumetricStyle::Cloud;
    vol.volumetric.densityScale = 14.0f;
    vol.volumetric.radianceScale = 1.0f;
    vol.volumetric.emissionStrength = 0.0f;
    vol.volumetric.albedo = {0.97f, 0.98f, 1.0f};
    vol.volumetric.phaseG1 = 0.65f;
    vol.volumetric.phaseG2 = -0.25f;
    vol.volumetric.phaseBlend = 0.72f;
    vol.volumetric.powderStrength = 0.45f;
    vol.volumetric.sunDir = normalize(sunDirIn);
    vol.volumetric.sunColor = {2.35f, 2.20f, 1.98f};
    vol.volumetric.ambientColor = {0.30f, 0.40f, 0.58f};

    vol.data.assign(static_cast<size_t>(resolution) * resolution * resolution * 4u, 0.0f);

    // Pass 1: sculpt cumulus density field (Worley billow + Perlin FBM)
    struct Lobe {
        Vec3 center;
        Vec3 invRadius;
        float weight;
    };
    const Lobe lobes[5] = {
        {{ 0.00f, -0.18f,  0.00f}, {1.35f, 2.40f, 1.60f}, 1.00f}, // Wide flat-ish cumulus base
        {{ 0.04f,  0.18f,  0.02f}, {2.05f, 1.75f, 2.15f}, 0.98f}, // Main towering turret
        {{-0.40f, -0.04f,  0.08f}, {2.45f, 2.55f, 2.55f}, 0.85f}, // Left cauliflower puff
        {{ 0.42f, -0.06f, -0.06f}, {2.35f, 2.50f, 2.45f}, 0.88f}, // Right puff
        {{-0.14f,  0.42f, -0.04f}, {2.85f, 2.75f, 2.85f}, 0.72f}  // Upper crown
    };

    const float invRes = 1.0f / static_cast<float>(resolution - 1u);
    cynnl::parallelFor(resolution, [&](uint32_t z0, uint32_t z1, uint32_t) {
        for (uint32_t z = z0; z < z1; ++z) {
            const float uz = static_cast<float>(z) * invRes;
            const float wz = uz * 2.0f - 1.0f;
            for (uint32_t y = 0; y < resolution; ++y) {
                const float uy = static_cast<float>(y) * invRes;
                const float wy = uy * 2.0f - 1.0f;
                for (uint32_t x = 0; x < resolution; ++x) {
                    const float ux = static_cast<float>(x) * invRes;
                    const float wx = ux * 2.0f - 1.0f;
                    const Vec3 p{wx, wy, wz};

                    // Soft edge fade to guarantee zero boundary leakage
                    const float boxMargin = std::max({std::abs(wx), std::abs(wy), std::abs(wz)});
                    if (boxMargin > 0.92f) {
                        continue;
                    }

                    float baseShape = 0.0f;
                    for (const auto& lb : lobes) {
                        const Vec3 q = (p - lb.center) * lb.invRadius;
                        const float r = length(q);
                        const float s = std::max(0.0f, 1.0f - r * r) * lb.weight;
                        baseShape = std::max(baseShape, s);
                    }
                    // Flatten bottom of cumulus base slightly
                    const float flatBase = smoothstep(-0.52f, -0.26f, wy);
                    baseShape *= flatBase;

                    if (baseShape <= 0.02f) {
                        continue;
                    }

                    const float perlin = fbm3D(p * 3.1f + Vec3{1.7f, 0.3f, 2.9f}, 4u, seed);
                    const float worleyLow = worleyBillow3D(p * 3.6f, seed + 17u);
                    const float worleyHi = worleyBillow3D(p * 7.2f, seed + 91u);
                    const float billow = 0.55f * perlin + 0.30f * worleyLow + 0.15f * worleyHi;

                    // Erode edges to create crisp cloud wisps & generous empty space
                    float density = (baseShape - (1.0f - billow) * 0.58f) * 2.25f;
                    density *= smoothstep(0.92f, 0.80f, boxMargin);
                    density = std::clamp(density, 0.0f, 1.0f);

                    if (density > 0.005f) {
                        vol.at(x, y, z, 0u) = density;
                    }
                }
            }
        }
    });

    // Pass 2: pre-integrated multi-octave multiple scattering light march toward sunDir
    const Vec3 sunDir = vol.volumetric.sunDir;
    const Vec3 sunColor = vol.volumetric.sunColor;
    const Vec3 ambColor = vol.volumetric.ambientColor;
    const float densityScale = vol.volumetric.densityScale;
    const float powderStrength = vol.volumetric.powderStrength;

    cynnl::parallelFor(resolution, [&](uint32_t z0, uint32_t z1, uint32_t) {
        for (uint32_t z = z0; z < z1; ++z) {
            const float uz = static_cast<float>(z) * invRes;
            const float wz = uz * 2.0f - 1.0f;
            for (uint32_t y = 0; y < resolution; ++y) {
                const float uy = static_cast<float>(y) * invRes;
                const float wy = uy * 2.0f - 1.0f;
                for (uint32_t x = 0; x < resolution; ++x) {
                    const float dLocal = vol.at(x, y, z, 0u);
                    if (dLocal <= 0.001f) {
                        continue;
                    }
                    const float ux = static_cast<float>(x) * invRes;
                    const float wx = ux * 2.0f - 1.0f;
                    const Vec3 p{wx, wy, wz};

                    // March 12 exponentially spaced shadow samples toward sunDir
                    float opticalDepth = 0.0f;
                    float stepLen = 0.045f;
                    float t = 0.025f;
                    for (int s = 0; s < 12; ++s) {
                        const Vec3 sp = p + sunDir * t;
                        if (std::abs(sp.x) >= 1.0f || std::abs(sp.y) >= 1.0f || std::abs(sp.z) >= 1.0f) {
                            break;
                        }
                        const Vec3 su = vol.aabb.worldToNorm(sp);
                        const float sd = vol.sampleChannelTrilinear(su, 0u);
                        opticalDepth += sd * densityScale * stepLen;
                        t += stepLen;
                        stepLen *= 1.22f;
                    }

                    // Multi-octave multiple scattering approximation (OzVolumes / Schneider)
                    float ms = 0.0f;
                    float a = 1.0f;
                    float b = 1.0f;
                    for (int oct = 0; oct < 4; ++oct) {
                        ms += a * std::exp(-opticalDepth * b);
                        a *= 0.52f;
                        b *= 0.48f;
                    }
                    ms *= 0.58f; // normalize energy

                    // Beer-Powder dark-edge silver lining modulation
                    const float powder = 1.0f - powderStrength * std::exp(-opticalDepth * 2.2f);
                    const float heightGrad = std::clamp((wy + 0.55f) / 1.15f, 0.15f, 1.0f);

                    // Pre-integrated scattered radiance stored in channels 1..3
                    const Vec3 light = sunColor * (ms * powder)
                                     + ambColor * (0.45f + 0.55f * heightGrad) * std::exp(-dLocal * 0.65f);

                    vol.at(x, y, z, 1u) = light.x;
                    vol.at(x, y, z, 2u) = light.y;
                    vol.at(x, y, z, 3u) = light.z;
                }
            }
        }
    });

    return vol;
}

DenseVolume3D generateSmokeFirePlume(uint32_t resolution, uint32_t seed) {
    DenseVolume3D vol;
    vol.mode = NrmMode::Volumetric;
    vol.dimX = resolution;
    vol.dimY = resolution;
    vol.dimZ = resolution;
    vol.channels = 4u;
    vol.aabb = {{-1.0f, -1.0f, -1.0f}, {1.0f, 1.0f, 1.0f}};
    vol.volumetric.style = VolumetricStyle::SmokeFire;
    vol.volumetric.densityScale = 15.0f;
    vol.volumetric.radianceScale = 1.0f;
    vol.volumetric.emissionStrength = 0.0f; // thermal radiance is encoded directly in channels 1..3
    vol.volumetric.albedo = {1.0f, 1.0f, 1.0f};
    vol.volumetric.phaseG1 = 0.35f;
    vol.volumetric.phaseG2 = -0.15f;
    vol.volumetric.phaseBlend = 0.65f;
    vol.volumetric.powderStrength = 0.0f;
    vol.volumetric.sunDir = normalize({0.5f, 0.7f, 0.5f});
    vol.volumetric.sunColor = {1.5f, 1.45f, 1.35f};
    vol.volumetric.ambientColor = {0.14f, 0.16f, 0.22f};

    vol.data.assign(static_cast<size_t>(resolution) * resolution * resolution * 4u, 0.0f);
    const float invRes = 1.0f / static_cast<float>(resolution - 1u);

    cynnl::parallelFor(resolution, [&](uint32_t z0, uint32_t z1, uint32_t) {
        for (uint32_t z = z0; z < z1; ++z) {
            const float wz = static_cast<float>(z) * invRes * 2.0f - 1.0f;
            for (uint32_t y = 0; y < resolution; ++y) {
                const float wy = static_cast<float>(y) * invRes * 2.0f - 1.0f;
                for (uint32_t x = 0; x < resolution; ++x) {
                    const float wx = static_cast<float>(x) * invRes * 2.0f - 1.0f;

                    const float boxMargin = std::max({std::abs(wx), std::abs(wy), std::abs(wz)});
                    if (boxMargin > 0.92f) {
                        continue;
                    }

                    // Height fraction h in [0, 1] from burner base (-0.82) to top (+0.85)
                    const float h = (wy + 0.82f) / 1.67f;
                    if (h < 0.0f || h > 1.0f) {
                        continue;
                    }

                    // Buoyant curl-like sideways drift + expanding plume radius
                    const Vec3 p{wx, wy, wz};
                    const float warpX = (fbm3D(p * 2.4f + Vec3{0.0f, -h * 2.2f, 3.1f}, 3u, seed) - 0.5f) * (0.28f + 0.42f * h);
                    const float warpZ = (fbm3D(p * 2.4f + Vec3{5.3f, -h * 2.2f, 1.7f}, 3u, seed + 53u) - 0.5f) * (0.28f + 0.42f * h);

                    const float driftX = 0.14f * std::sin(h * 3.2f) + warpX;
                    const float driftZ = 0.09f * std::cos(h * 2.7f) + warpZ;
                    const float radialDist = std::sqrt((wx - driftX) * (wx - driftX) + (wz - driftZ) * (wz - driftZ));

                    const float plumeRadius = 0.24f + 0.34f * std::pow(h, 0.78f);
                    const float radialMask = smoothstep(plumeRadius, plumeRadius * 0.18f, radialDist);
                    const float heightMask = smoothstep(0.0f, 0.08f, h) * smoothstep(1.0f, 0.78f, h);

                    const float turb = fbm3D(p * 4.5f - Vec3{0.0f, h * 3.5f, 0.0f}, 4u, seed + 199u);
                    const float wBillow = worleyBillow3D(p * 4.2f, seed + 307u);
                    const float detail = 0.60f * turb + 0.40f * wBillow;

                    float density = (radialMask * heightMask - (1.0f - detail) * 0.42f) * 1.95f;
                    density *= smoothstep(0.92f, 0.82f, boxMargin);
                    density = std::clamp(density, 0.0f, 1.0f);
                    if (density <= 0.008f) {
                        continue;
                    }

                    // Temperature peaks in lower central core, cools rapidly into dark smoke above
                    const float coreMask = smoothstep(0.46f, 0.04f, h) *
                                           smoothstep(plumeRadius * 0.78f, 0.02f, radialDist);
                    const float temp = std::clamp(coreMask * (0.65f + 0.75f * detail), 0.0f, 1.0f);

                    // Blackbody ramp for hot fire + sunlit soot smoke
                    Vec3 fireEmit{0.0f, 0.0f, 0.0f};
                    if (temp > 0.12f) {
                        const float t = (temp - 0.12f) / 0.88f;
                        const float intensity = 4.2f * t * t;
                        fireEmit = {
                            intensity * std::clamp(1.15f, 0.0f, 1.5f),
                            intensity * std::clamp(t * 1.05f, 0.0f, 1.0f),
                            intensity * std::clamp(t * t * 0.70f, 0.0f, 1.0f)
                        };
                    }

                    // Cool smoke lit slightly from top-right + warm underglow from the fire below
                    const float topLit = 0.10f + 0.16f * std::clamp(0.5f + 0.5f * (wx + wy) * 0.7f, 0.0f, 1.0f);
                    const float underglow = smoothstep(0.68f, 0.12f, h) * smoothstep(plumeRadius * 1.1f, 0.1f, radialDist) * 0.45f;
                    const Vec3 smokeColor{
                        topLit + underglow * 1.0f,
                        topLit * 0.98f + underglow * 0.36f,
                        topLit * 1.04f + underglow * 0.08f
                    };

                    const Vec3 radiance = smokeColor + fireEmit;
                    vol.at(x, y, z, 0u) = density;
                    vol.at(x, y, z, 1u) = radiance.x;
                    vol.at(x, y, z, 2u) = radiance.y;
                    vol.at(x, y, z, 3u) = radiance.z;
                }
            }
        }
    });

    return vol;
}

float evalOrganicArchSdfAnalytical(const Vec3& p) noexcept {
    // Sculpted organic arch: two tapered pillars + semicircular arch + ground plinth + levitating central orb
    const float pillarL = sdCapsule(p, {-0.52f, -0.68f, 0.0f}, {-0.50f, 0.10f, 0.0f}, 0.17f);
    const float pillarR = sdCapsule(p, { 0.52f, -0.68f, 0.0f}, { 0.50f, 0.10f, 0.0f}, 0.17f);

    // Upper half torus arch centered at (0, 0.10, 0)
    Vec3 qArch = p - Vec3{0.0f, 0.10f, 0.0f};
    qArch.y = std::max(qArch.y, 0.0f);
    const float arch = sdTorusXY(qArch, 0.50f, 0.17f);

    const float base = sdRoundBox(p - Vec3{0.0f, -0.70f, 0.0f}, {0.68f, 0.07f, 0.24f}, 0.05f);
    const float orb = length(p - Vec3{0.0f, -0.05f, 0.0f}) - 0.22f;

    float dArch = smin(pillarL, pillarR, 0.08f);
    dArch = smin(dArch, arch, 0.12f);
    dArch = smin(dArch, base, 0.10f);

    // Subtle organic gyroid surface relief carved into the arch (strictly Lipschitz <= 1.0)
    const float freq = 8.0f;
    const float gx = p.x * freq;
    const float gy = p.y * freq;
    const float gz = p.z * freq;
    const float gyroid = (std::sin(gx) * std::cos(gy) + std::sin(gy) * std::cos(gz) + std::sin(gz) * std::cos(gx)) / freq;
    const float carvedArch = std::max(dArch, -(std::abs(gyroid) - 0.032f) * 0.35f + dArch * 0.65f);
    // Scale by 0.84 to guarantee |grad(sdf)| <= 1.0 everywhere for exact sphere tracing & over-relaxation
    const float sculpted = (dArch + 0.022f * std::sin(gx) * std::cos(gy) * std::cos(gz)) * 0.84f;
    const float dCombined = std::min(smin(sculpted, carvedArch * 0.84f, 0.02f), orb);
    return dCombined;
}

DenseVolume3D generateOrganicArchSdf(uint32_t resolution, uint32_t /*seed*/) {
    DenseVolume3D vol;
    vol.mode = NrmMode::Surface;
    vol.dimX = resolution;
    vol.dimY = resolution;
    vol.dimZ = resolution;
    vol.channels = 1u;
    vol.aabb = {{-1.0f, -1.0f, -1.0f}, {1.0f, 1.0f, 1.0f}};
    vol.surface.sdfScale = 2.0f;
    vol.surface.overRelaxOmega = 1.4f;
    vol.surface.hitEpsilon = 2.0e-3f;
    vol.surface.maxSteps = 96u;
    vol.surface.bisectionSteps = 3u;
    vol.surface.normalEps = 3.0e-3f;

    vol.data.assign(static_cast<size_t>(resolution) * resolution * resolution, 0.0f);
    const float invRes = 1.0f / static_cast<float>(resolution - 1u);

    cynnl::parallelFor(resolution, [&](uint32_t z0, uint32_t z1, uint32_t) {
        for (uint32_t z = z0; z < z1; ++z) {
            const float wz = static_cast<float>(z) * invRes * 2.0f - 1.0f;
            for (uint32_t y = 0; y < resolution; ++y) {
                const float wy = static_cast<float>(y) * invRes * 2.0f - 1.0f;
                for (uint32_t x = 0; x < resolution; ++x) {
                    const float wx = static_cast<float>(x) * invRes * 2.0f - 1.0f;
                    vol.at(x, y, z, 0u) = evalOrganicArchSdfAnalytical({wx, wy, wz});
                }
            }
        }
    });

    return vol;
}

Status saveRawVolumeBin(const DenseVolume3D& vol, const std::filesystem::path& path) {
    if (!vol.valid()) {
        return Status::error(StatusCode::InvalidArgument, "Invalid DenseVolume3D for raw .bin export");
    }
    RawVolumeHeader hdr{};
    std::memcpy(hdr.magic, "CYV3", 4);
    hdr.dimX = vol.dimX;
    hdr.dimY = vol.dimY;
    hdr.dimZ = vol.dimZ;
    hdr.channels = vol.channels;
    hdr.mode = static_cast<uint32_t>(vol.mode);
    hdr.minB[0] = vol.aabb.minBounds.x;
    hdr.minB[1] = vol.aabb.minBounds.y;
    hdr.minB[2] = vol.aabb.minBounds.z;
    hdr.maxB[0] = vol.aabb.maxBounds.x;
    hdr.maxB[1] = vol.aabb.maxBounds.y;
    hdr.maxB[2] = vol.aabb.maxBounds.z;

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        return Status::error(StatusCode::IoError, "Failed to open raw volume .bin for writing");
    }
    ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    ofs.write(reinterpret_cast<const char*>(vol.data.data()),
              static_cast<std::streamsize>(vol.data.size() * sizeof(float)));
    if (!ofs.good()) {
        return Status::error(StatusCode::IoError, "Failed writing raw volume .bin");
    }
    return Status::success();
}

Result<DenseVolume3D> loadRawVolumeBin(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        return Status::error(StatusCode::IoError, "Failed to open raw volume .bin for reading");
    }
    RawVolumeHeader hdr{};
    ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!ifs.good() || std::memcmp(hdr.magic, "CYV3", 4) != 0) {
        return Status::error(StatusCode::InvalidFormat, "Invalid CYV3 raw volume header");
    }
    if (hdr.dimX == 0 || hdr.dimY == 0 || hdr.dimZ == 0 || hdr.dimX > 1024 || hdr.dimY > 1024 || hdr.dimZ > 1024 ||
        hdr.channels == 0 || hdr.channels > 8 || hdr.mode > 1u) {
        return Status::error(StatusCode::InvalidFormat, "Unsupported raw volume dimensions or channels");
    }

    DenseVolume3D vol;
    vol.mode = static_cast<NrmMode>(hdr.mode);
    vol.dimX = hdr.dimX;
    vol.dimY = hdr.dimY;
    vol.dimZ = hdr.dimZ;
    vol.channels = hdr.channels;
    vol.aabb.minBounds = {hdr.minB[0], hdr.minB[1], hdr.minB[2]};
    vol.aabb.maxBounds = {hdr.maxB[0], hdr.maxB[1], hdr.maxB[2]};

    const uint64_t count = static_cast<uint64_t>(hdr.dimX) * hdr.dimY * hdr.dimZ * hdr.channels;
    vol.data.resize(static_cast<size_t>(count));
    ifs.read(reinterpret_cast<char*>(vol.data.data()), static_cast<std::streamsize>(count * sizeof(float)));
    if (!ifs.good()) {
        return Status::error(StatusCode::IoError, "Truncated raw volume .bin payload");
    }
    return vol;
}

} // namespace cynrm
