// Copyright (c) 2026 CyNRM Contributors
// SPDX-License-Identifier: MIT

#include "cynrm/core/raymarch_cpu.hpp"
#include "cynrm/core/lighting.hpp"

#include "cynnl/core/thread_pool.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <mutex>
#include <numeric>
#include <string>

namespace cynrm {

namespace {

[[nodiscard]] Vec3 evalSkyBackground(const Vec3& rayDir, const RaymarchSettings& settings) noexcept {
    const float t = std::clamp(rayDir.y * 0.5f + 0.5f, 0.0f, 1.0f);
    return lerp(settings.backgroundHorizon, settings.backgroundColor, std::pow(t, 0.65f));
}

[[nodiscard]] VolumetricFrameOutput emptyVolumetricFrame(uint32_t width, uint32_t height) {
    VolumetricFrameOutput out;
    out.width = width;
    out.height = height;
    const size_t pixelCount = static_cast<size_t>(width) * height;
    out.radianceTransmittance.resize(pixelCount, {0.0f, 0.0f, 0.0f, 1.0f});
    out.compositedRgb.resize(pixelCount, {0.0f, 0.0f, 0.0f});
    out.stepCounts.resize(pixelCount, 0u);
    return out;
}

[[nodiscard]] SurfaceFrameOutput emptySurfaceFrame(const CameraParams& camera, uint32_t width, uint32_t height) {
    SurfaceFrameOutput out;
    out.width = width;
    out.height = height;
    const size_t pixelCount = static_cast<size_t>(width) * height;
    out.hitDepth.resize(pixelCount, camera.farPlane);
    out.worldNormal.resize(pixelCount, {0.0f, 0.0f, 0.0f});
    out.hitMask.resize(pixelCount, 0u);
    out.stepCounts.resize(pixelCount, 0u);
    out.shadedRgb.resize(pixelCount, {0.0f, 0.0f, 0.0f});
    return out;
}

[[nodiscard]] Status firstError(const std::vector<Status>& all) {
    for (const Status& st : all) {
        if (!st.ok()) {
            return st;
        }
    }
    return Status::success();
}

// Network and the memory of its inference, for one chunk of a parallelFor.
class NetworkEvaluator {
public:
    NetworkEvaluator(const cynnl::CpuNetwork& net, cynnl::CpuPrecisionMode precision)
        : net_(&net), precision_(precision) {
        auto ws = cynnl::CpuInferWorkspace::create(net, 1u);
        if (ws.ok()) {
            workspace_ = std::move(ws.value());
        } else {
            status_ = ws.status();
        }
    }

    // First error of this evaluator. After it, nothing is evaluated: `out` keeps its values.
    [[nodiscard]] const Status& status() const noexcept { return status_; }

    void operator()(const Vec3& u, const Vec3& rayDir, float* out) {
        if (!status_.ok()) {
            return;
        }
        const float in[6] = {
            std::clamp(u.x, 0.0f, 1.0f), std::clamp(u.y, 0.0f, 1.0f), std::clamp(u.z, 0.0f, 1.0f),
            rayDir.x, rayDir.y, rayDir.z
        };
        Status st = net_->infer(std::span<const float>(in, net_->inputDim()), std::span<float>(out, net_->outputDim()),
                                1u, workspace_, /*useEmaWeights=*/true, /*networkId=*/0u, precision_);
        if (!st.ok()) {
            status_ = std::move(st);
        }
    }

private:
    const cynnl::CpuNetwork* net_;
    cynnl::CpuPrecisionMode precision_;
    cynnl::CpuInferWorkspace workspace_;
    Status status_ = Status::success();
};

struct DenseVolumeEvaluator {
    const DenseVolume3D& vol;
    [[nodiscard]] Status status() const { return Status::success(); }
    void operator()(const Vec3& u, const Vec3&, float* out) const { vol.sampleTrilinear(u, out); }
};

struct DenseSdfEvaluator {
    const DenseVolume3D& vol;
    [[nodiscard]] Status status() const { return Status::success(); }
    float operator()(const Vec3& worldPos) const { return vol.sampleChannelTrilinear(vol.aabb.worldToNorm(worldPos), 0u); }
};

// `makeEvaluator`: called once per chunk of rows, so that no two threads share an evaluator.
template <typename MakeEvaluatorFn>
VolumetricFrameOutput raymarchVolumetricGeneric(
    const Aabb& aabb,
    const VolumetricParams& vp,
    const OccupancyMajorantGrid3D* occGrid,
    const CameraParams& camera,
    uint32_t width, uint32_t height,
    const RaymarchSettings& settings,
    SceneDepthView sceneDepth,
    const LightGrid& lightDensity, // empty when settings.dynamicLight is not set
    MakeEvaluatorFn&& makeEvaluator)
{
    VolumetricFrameOutput out = emptyVolumetricFrame(width, height);
    const size_t pixelCount = static_cast<size_t>(width) * height;

    const float diag = length(aabb.extent());
    const int maxSamples = static_cast<int>(std::clamp(settings.maxSteps, 1u, 1u << 30));
    const bool relight = settings.dynamicLight.has_value();
    const VolumetricLight light = settings.dynamicLight.value_or(bakedLight(vp));
    const Vec3 sunDir = normalize(light.sunDir);
    const LightGrid sunDepth = relight ? buildSunDepth(lightDensity, aabb, sunDir) : LightGrid{};
    const bool useSkip = settings.enableEmptySpaceSkipping && occGrid != nullptr && occGrid->valid();

    std::vector<uint64_t> rowSteps(height, 0u);
    std::vector<uint64_t> rowSkipped(height, 0u);
    std::vector<Status> rowStatus(height, Status::success()); // first row of each chunk

    cynnl::parallelFor(height, [&](uint32_t y0, uint32_t y1, uint32_t) {
        auto evalSample = makeEvaluator();
        for (uint32_t y = y0; y < y1; ++y) {
            uint64_t localSteps = 0;
            uint64_t localSkipped = 0;
            const float uvY = (static_cast<float>(y) + 0.5f) / static_cast<float>(height);
            for (uint32_t x = 0; x < width; ++x) {
                const uint32_t idx = y * width + x;
                const float uvX = (static_cast<float>(x) + 0.5f) / static_cast<float>(width);
                const Ray ray = camera.generateRay(uvX, uvY);

                const float maxRayT = std::min(camera.farPlane, sceneDepth.at(idx, camera.farPlane));
                float t0 = 0.0f, t1 = 0.0f;

                Vec3 accumRad{0.0f, 0.0f, 0.0f};
                float transmittance = 1.0f;
                uint32_t steps = 0u;

                if (intersectRayAabb(ray, aabb, camera.nearPlane, maxRayT, t0, t1)) {
                    const float stepSize = volumetricStepSize(diag, t1 - t0, settings);
                    const float jitter = settings.enableJitter
                        ? interleavedGradientNoise(x, y, settings.frameIndex)
                        : 0.5f;
                    const float cosTheta = dot(ray.dir, sunDir);
                    const float phaseIsoRatio = 4.0f * 3.14159265358979323846f * dualLobePhase(cosTheta, vp);
                    // Blend isotropic multiple scattering with directional phase lobe
                    const float phaseMod = (vp.style == VolumetricStyle::Cloud)
                        ? std::clamp(0.68f + 0.32f * phaseIsoRatio, 0.45f, 1.85f)
                        : 1.0f;

                    // Sample k stands for [t0 + k * stepSize, t0 + (k + 1) * stepSize], cut at t1, and lies
                    // inside it: the lengths of the samples add up to the length of the ray in the box.
                    int k = 0;
                    auto integrateSegment = [&](float segStart, float segEnd) -> bool {
                        k = std::max(k, static_cast<int>(std::floor((segStart - t0) / stepSize)));
                        for (; k < maxSamples; ++k) {
                            const float sampleStart = t0 + static_cast<float>(k) * stepSize;
                            const float dt = std::min(stepSize, t1 - sampleStart);
                            const float t = sampleStart + jitter * dt;
                            if (dt <= 0.0f || t >= segEnd) {
                                break;
                            }
                            if (t < segStart) {
                                continue;
                            }
                            const Vec3 worldPos = ray.at(t);
                            const Vec3 u = aabb.worldToNorm(worldPos);

                            float sampleOut[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                            evalSample(u, ray.dir, sampleOut);
                            ++steps;

                            const float sigma = std::max(0.0f, sampleOut[0]) * vp.densityScale;
                            if (sigma > 1e-5f) {
                                const float stepTrans = std::exp(-sigma * dt);
                                const float alpha = 1.0f - stepTrans;

                                Vec3 rad = relight
                                    ? scatteredLight(light, sampleLightGrid(sunDepth, u) * vp.densityScale,
                                                     std::max(0.0f, sampleOut[0]), u.y)
                                    : maxVec({sampleOut[1], sampleOut[2], sampleOut[3]}, {0.0f, 0.0f, 0.0f});
                                rad = rad * vp.radianceScale * vp.albedo * phaseMod;
                                if (vp.emissionStrength > 0.0f && !relight) {
                                    rad += rad * (vp.emissionStrength * dt);
                                }

                                accumRad += rad * (transmittance * alpha);
                                transmittance *= stepTrans;

                                if (transmittance < settings.transmittanceThreshold) {
                                    transmittance = 0.0f;
                                    return false;
                                }
                            }
                        }
                        return true;
                    };

                    if (useSkip) {
                        const auto ddaStats = occGrid->traverseDda(
                            ray, aabb, t0, t1,
                            [&](uint32_t, uint32_t, uint32_t, float cEnter, float cExit, float) -> bool {
                                return integrateSegment(cEnter, cExit);
                            });
                        localSkipped += ddaStats.cellsSkipped;
                    } else {
                        integrateSegment(t0, std::numeric_limits<float>::infinity());
                    }
                }

                transmittance = std::clamp(transmittance, 0.0f, 1.0f);
                const Vec3 bg = evalSkyBackground(ray.dir, settings);
                out.radianceTransmittance[idx] = {accumRad.x, accumRad.y, accumRad.z, transmittance};
                out.compositedRgb[idx] = accumRad + bg * transmittance;
                out.stepCounts[idx] = steps;
                localSteps += steps;
            }
            rowSteps[y] = localSteps;
            rowSkipped[y] = localSkipped;
        }
        rowStatus[y0] = evalSample.status();
    });
    out.status = firstError(rowStatus);

    const uint64_t totalSteps = std::accumulate(rowSteps.begin(), rowSteps.end(), uint64_t{0});
    const uint64_t totalSkipped = std::accumulate(rowSkipped.begin(), rowSkipped.end(), uint64_t{0});
    out.avgStepsPerPixel = pixelCount > 0 ? static_cast<double>(totalSteps) / static_cast<double>(pixelCount) : 0.0;
    out.avgSkippedCellsPerPixel = pixelCount > 0 ? static_cast<double>(totalSkipped) / static_cast<double>(pixelCount) : 0.0;
    return out;
}

// `makeEvaluator`: as for raymarchVolumetricGeneric().
template <typename MakeEvaluatorFn>
SurfaceFrameOutput raymarchSurfaceGeneric(
    const Aabb& aabb,
    const SurfaceParams& sp,
    const OccupancyMajorantGrid3D* occGrid,
    const CameraParams& camera,
    uint32_t width, uint32_t height,
    const RaymarchSettings& settings,
    SceneDepthView sceneDepth,
    MakeEvaluatorFn&& makeEvaluator)
{
    SurfaceFrameOutput out = emptySurfaceFrame(camera, width, height);
    const size_t pixelCount = static_cast<size_t>(width) * height;

    const float omega = settings.enableOverRelaxation ? std::clamp(sp.overRelaxOmega, 1.0f, 1.6f) : 1.0f;
    const bool useSkip = settings.enableEmptySpaceSkipping && occGrid != nullptr && occGrid->valid();
    const Vec3 keyLight = normalize({0.55f, 0.72f, 0.42f});

    std::vector<uint64_t> rowSteps(height, 0u);
    std::vector<uint32_t> rowHits(height, 0u);
    std::vector<Status> rowStatus(height, Status::success()); // first row of each chunk

    cynnl::parallelFor(height, [&](uint32_t y0, uint32_t y1, uint32_t) {
        auto evalSdfWorld = makeEvaluator();
        for (uint32_t y = y0; y < y1; ++y) {
            uint64_t localSteps = 0;
            uint32_t localHits = 0;
            const float uvY = (static_cast<float>(y) + 0.5f) / static_cast<float>(height);
            for (uint32_t x = 0; x < width; ++x) {
                const uint32_t idx = y * width + x;
                const float uvX = (static_cast<float>(x) + 0.5f) / static_cast<float>(width);
                const Ray ray = camera.generateRay(uvX, uvY);
                const float maxRayT = std::min(camera.farPlane, sceneDepth.at(idx, camera.farPlane));

                float t0 = 0.0f, t1 = 0.0f;
                bool hit = false;
                float hitT = maxRayT;
                uint32_t steps = 0u;

                if (intersectRayAabb(ray, aabb, camera.nearPlane, maxRayT, t0, t1)) {
                    float tCursor = t0;
                    float prevT = t0;
                    float prevRadius = 0.0f;
                    float prevStepLen = 0.0f;

                    auto traceSegment = [&](float segStart, float segEnd) -> bool {
                        if (segStart > tCursor + 1e-5f) {
                            // DDA jumped across empty cells: start fresh at cell entry
                            tCursor = segStart;
                            prevT = segStart;
                            prevRadius = 0.0f;
                            prevStepLen = 0.0f;
                        }
                        float t = tCursor;

                        while (t < segEnd && steps < sp.maxSteps) {
                            const float d = evalSdfWorld(ray.at(t));
                            ++steps;

                            // Over-relaxation rollback check (Keinert et al. 2014):
                            // Safe iff spheres at prevT (radius prevRadius) and t (radius |d|) overlap.
                            if (omega > 1.0f && prevStepLen > 0.0f && (prevRadius + std::abs(d) < prevStepLen)) {
                                t = prevT + prevRadius;
                                prevStepLen = 0.0f;
                                prevRadius = 0.0f;
                                if (t >= segEnd) {
                                    break;
                                }
                                continue;
                            }

                            if (d <= sp.hitEpsilon) {
                                // Secant / bisection refinement in [prevT, t]
                                float lo = prevT;
                                float hi = t;
                                float dLo = (prevRadius > 0.0f) ? prevRadius : evalSdfWorld(ray.at(lo));
                                float dHi = d;
                                for (uint32_t b = 0; b < sp.bisectionSteps; ++b) {
                                    float mid = 0.5f * (lo + hi);
                                    if (dLo > 0.0f && dHi < 0.0f && (dLo - dHi) > 1e-6f) {
                                        const float frac = std::clamp(dLo / (dLo - dHi), 0.1f, 0.9f);
                                        mid = lo + (hi - lo) * frac;
                                    }
                                    const float dMid = evalSdfWorld(ray.at(mid));
                                    ++steps;
                                    if (dMid <= 0.0f) {
                                        hi = mid;
                                        dHi = dMid;
                                    } else {
                                        lo = mid;
                                        dLo = dMid;
                                    }
                                }
                                hit = true;
                                hitT = 0.5f * (lo + hi);
                                return false;
                            }

                            prevT = t;
                            prevRadius = d;
                            prevStepLen = std::max(d * omega, sp.hitEpsilon * 0.5f);
                            if (t + prevStepLen >= segEnd) {
                                // No evaluation will check an enlarged step that leaves the segment.
                                prevStepLen = d;
                            }
                            t += prevStepLen;
                        }
                        tCursor = t;
                        return steps < sp.maxSteps;
                    };

                    if (useSkip) {
                        // Cells that follow each other make one segment.
                        float segStart = t0;
                        float segEnd = t0;
                        bool tracing = true;
                        occGrid->traverseDda(
                            ray, aabb, t0, t1,
                            [&](uint32_t, uint32_t, uint32_t, float cEnter, float cExit, float) -> bool {
                                if (cEnter > segEnd) {
                                    tracing = traceSegment(segStart, segEnd);
                                    segStart = cEnter;
                                }
                                segEnd = cExit;
                                return tracing;
                            });
                        if (tracing) {
                            traceSegment(segStart, segEnd);
                        }
                    } else {
                        traceSegment(t0, t1);
                    }
                }

                if (hit && hitT <= maxRayT) {
                    const Vec3 hp = ray.at(hitT);
                    // 4-point tetrahedral normal
                    const float e = sp.normalEps;
                    const Vec3 k0{ 1.0f, -1.0f, -1.0f};
                    const Vec3 k1{-1.0f, -1.0f,  1.0f};
                    const Vec3 k2{-1.0f,  1.0f, -1.0f};
                    const Vec3 k3{ 1.0f,  1.0f,  1.0f};
                    const Vec3 n = normalize(
                        k0 * evalSdfWorld(hp + k0 * e) +
                        k1 * evalSdfWorld(hp + k1 * e) +
                        k2 * evalSdfWorld(hp + k2 * e) +
                        k3 * evalSdfWorld(hp + k3 * e));

                    out.hitDepth[idx] = hitT;
                    out.worldNormal[idx] = n;
                    out.hitMask[idx] = 1u;

                    const float ndl = std::max(dot(n, keyLight), 0.0f);
                    const Vec3 nColor = (n * 0.5f + Vec3{0.5f, 0.5f, 0.5f});
                    out.shadedRgb[idx] = nColor * (0.28f + 0.72f * ndl);
                    ++localHits;
                } else {
                    out.shadedRgb[idx] = evalSkyBackground(ray.dir, settings) * 0.35f;
                }

                out.stepCounts[idx] = steps;
                localSteps += steps;
            }
            rowSteps[y] = localSteps;
            rowHits[y] = localHits;
        }
        rowStatus[y0] = evalSdfWorld.status();
    });
    out.status = firstError(rowStatus);

    const uint64_t totalSteps = std::accumulate(rowSteps.begin(), rowSteps.end(), uint64_t{0});
    out.totalHits = std::accumulate(rowHits.begin(), rowHits.end(), uint32_t{0});
    out.avgStepsPerPixel = pixelCount > 0 ? static_cast<double>(totalSteps) / static_cast<double>(pixelCount) : 0.0;
    return out;
}

[[nodiscard]] inline uint8_t toSrgbByte(float linear, bool applyTonemap) noexcept {
    float v = std::max(0.0f, linear);
    if (applyTonemap) {
        // ACES Narkowicz filmic tone mapping
        v = (v * (2.51f * v + 0.03f)) / (v * (2.43f * v + 0.59f) + 0.14f);
    }
    v = std::clamp(v, 0.0f, 1.0f);
    const float srgb = (v <= 0.0031308f) ? (12.92f * v) : (1.055f * std::pow(v, 1.0f / 2.4f) - 0.055f);
    return static_cast<uint8_t>(std::clamp(std::round(srgb * 255.0f), 0.0f, 255.0f));
}

[[nodiscard]] Vec3 turboColormap(float t) noexcept {
    t = std::clamp(t, 0.0f, 1.0f);
    // Compact smooth false-color ramp: deep navy -> cyan -> green -> yellow -> red
    const float r = std::clamp(1.5f - std::abs(4.0f * t - 3.0f), 0.0f, 1.0f);
    const float g = std::clamp(1.5f - std::abs(4.0f * t - 2.0f), 0.0f, 1.0f);
    const float b = std::clamp(1.5f - std::abs(4.0f * t - 1.0f), 0.0f, 1.0f);
    return {r, g, b};
}

} // namespace

VolumetricFrameOutput renderDenseVolumeCpu(const DenseVolume3D& vol,
                                           const OccupancyMajorantGrid3D* occGrid,
                                           const CameraParams& camera,
                                           uint32_t width, uint32_t height,
                                           const RaymarchSettings& settings,
                                           SceneDepthView sceneDepth)
{
    return raymarchVolumetricGeneric(
        vol.aabb, vol.volumetric, occGrid, camera, width, height, settings, sceneDepth,
        settings.dynamicLight ? buildLightDensity(vol) : LightGrid{},
        [&]() { return DenseVolumeEvaluator{vol}; });
}

SurfaceFrameOutput renderDenseSdfCpu(const DenseVolume3D& sdfVol,
                                     const OccupancyMajorantGrid3D* occGrid,
                                     const CameraParams& camera,
                                     uint32_t width, uint32_t height,
                                     const RaymarchSettings& settings,
                                     SceneDepthView sceneDepth)
{
    return raymarchSurfaceGeneric(
        sdfVol.aabb, sdfVol.surface, occGrid, camera, width, height, settings, sceneDepth,
        [&]() { return DenseSdfEvaluator{sdfVol}; });
}

struct CpuNrmSession::LightDensity {
    std::once_flag once;
    LightGrid grid;
    Status status = Status::success();
};

Result<CpuNrmSession> CpuNrmSession::create(NrmAsset asset) {
    if (!asset.valid()) {
        return Status::error(StatusCode::InvalidArgument, 
                             std::string("Invalid NrmAsset for CpuNrmSession: ") + asset.invalidReason());
    }
    CpuNrmSession sess;
    sess.asset_ = std::move(asset);
    sess.lightDensity_ = std::make_shared<LightDensity>();
    return sess;
}

VolumetricFrameOutput CpuNrmSession::renderVolumetric(const CameraParams& camera,
                                                      uint32_t width, uint32_t height,
                                                      const RaymarchSettings& settings,
                                                      SceneDepthView sceneDepth,
                                                      cynnl::CpuPrecisionMode precision) const
{
    const auto failed = [&](Status status) {
        VolumetricFrameOutput out = emptyVolumetricFrame(width, height);
        out.status = std::move(status);
        return out;
    };
    if (asset_.mode != NrmMode::Volumetric || !asset_.valid()) {
        return failed(Status::error(StatusCode::InvalidArgument, "renderVolumetric: the session has no volumetric asset"));
    }
    const auto& net = *asset_.network;
    if (settings.dynamicLight) {
        std::call_once(lightDensity_->once, [this]() {
            auto grid = buildLightDensity(asset_);
            if (grid.ok()) {
                lightDensity_->grid = std::move(grid.value());
            } else {
                lightDensity_->status = grid.status();
            }
        });
        if (!lightDensity_->status.ok()) {
            return failed(lightDensity_->status);
        }
    }

    return raymarchVolumetricGeneric(
        asset_.aabb, asset_.volumetric, &asset_.occupancyGrid, camera, width, height, settings, sceneDepth,
        lightDensity_->grid,
        [&]() { return NetworkEvaluator(net, precision); });
}

SurfaceFrameOutput CpuNrmSession::renderSurface(const CameraParams& camera,
                                                uint32_t width, uint32_t height,
                                                const RaymarchSettings& settings,
                                                SceneDepthView sceneDepth,
                                                cynnl::CpuPrecisionMode precision) const
{
    if (asset_.mode != NrmMode::Surface || !asset_.valid()) {
        SurfaceFrameOutput out = emptySurfaceFrame(camera, width, height);
        out.status = Status::error(StatusCode::InvalidArgument, "renderSurface: the session has no surface asset");
        return out;
    }
    const auto& net = *asset_.network;
    const float sdfScale = asset_.surface.sdfScale;
    const Aabb aabb = asset_.aabb;

    struct Evaluator {
        NetworkEvaluator eval;
        const Aabb& aabb;
        float sdfScale;
        [[nodiscard]] const Status& status() const noexcept { return eval.status(); }
        float operator()(const Vec3& worldPos) {
            float out = 1.0f; // far from any surface if the network cannot be evaluated
            eval(aabb.worldToNorm(worldPos), Vec3{}, &out);
            return out * sdfScale;
        }
    };
    return raymarchSurfaceGeneric(
        asset_.aabb, asset_.surface, &asset_.occupancyGrid, camera, width, height, settings, sceneDepth,
        [&]() { return Evaluator{NetworkEvaluator(net, precision), aabb, sdfScale}; });
}

ImageQualityMetrics computeImageQuality(std::span<const Vec3> refImg,
                                        std::span<const Vec3> testImg,
                                        uint32_t width, uint32_t height)
{
    ImageQualityMetrics m{};
    const size_t n = std::min(refImg.size(), testImg.size());
    if (n == 0 || width == 0 || height == 0) {
        return m;
    }

    auto tonemap = [](float v) noexcept {
        v = std::max(0.0f, v);
        return std::clamp((v * (2.51f * v + 0.03f)) / (v * (2.43f * v + 0.59f) + 0.14f), 0.0f, 1.0f);
    };

    double sumSq = 0.0;
    std::vector<double> lumRef(n);
    std::vector<double> lumTest(n);

    for (size_t i = 0; i < n; ++i) {
        const double rr = tonemap(refImg[i].x), rg = tonemap(refImg[i].y), rb = tonemap(refImg[i].z);
        const double tr = tonemap(testImg[i].x), tg = tonemap(testImg[i].y), tb = tonemap(testImg[i].z);
        const double dr = rr - tr, dg = rg - tg, db = rb - tb;
        sumSq += (dr * dr + dg * dg + db * db) / 3.0;
        lumRef[i] = 0.2126 * rr + 0.7152 * rg + 0.0722 * rb;
        lumTest[i] = 0.2126 * tr + 0.7152 * tg + 0.0722 * tb;
    }

    m.mse = sumSq / static_cast<double>(n);
    m.psnrDb = (m.mse > 1e-12) ? (10.0 * std::log10(1.0 / m.mse)) : 99.0;

    // 8x8 block SSIM over luminance
    constexpr uint32_t kWin = 8u;
    constexpr double C1 = 0.01 * 0.01;
    constexpr double C2 = 0.03 * 0.03;
    double ssimSum = 0.0;
    uint32_t blockCount = 0u;

    for (uint32_t by = 0; by + kWin <= height; by += kWin) {
        for (uint32_t bx = 0; bx + kWin <= width; bx += kWin) {
            double muX = 0.0, muY = 0.0;
            for (uint32_t dy = 0; dy < kWin; ++dy) {
                for (uint32_t dx = 0; dx < kWin; ++dx) {
                    const size_t idx = static_cast<size_t>(by + dy) * width + (bx + dx);
                    muX += lumRef[idx];
                    muY += lumTest[idx];
                }
            }
            const double invN = 1.0 / static_cast<double>(kWin * kWin);
            muX *= invN;
            muY *= invN;

            double varX = 0.0, varY = 0.0, covXY = 0.0;
            for (uint32_t dy = 0; dy < kWin; ++dy) {
                for (uint32_t dx = 0; dx < kWin; ++dx) {
                    const size_t idx = static_cast<size_t>(by + dy) * width + (bx + dx);
                    const double ex = lumRef[idx] - muX;
                    const double ey = lumTest[idx] - muY;
                    varX += ex * ex;
                    varY += ey * ey;
                    covXY += ex * ey;
                }
            }
            varX *= invN;
            varY *= invN;
            covXY *= invN;

            const double num = (2.0 * muX * muY + C1) * (2.0 * covXY + C2);
            const double den = (muX * muX + muY * muY + C1) * (varX + varY + C2);
            ssimSum += num / std::max(den, 1e-12);
            ++blockCount;
        }
    }
    m.ssim = (blockCount > 0u) ? (ssimSum / static_cast<double>(blockCount)) : 1.0;
    return m;
}

Status writePpmRgb(const std::filesystem::path& path,
                   std::span<const Vec3> rgb,
                   uint32_t width, uint32_t height,
                   bool applyTonemap)
{
    if (rgb.size() < static_cast<size_t>(width) * height) {
        return Status::error(StatusCode::InvalidArgument, "RGB buffer smaller than width*height");
    }
    std::error_code ec;
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path(), ec);
    }
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        return Status::error(StatusCode::IoError, "Failed to open PPM file for writing");
    }
    ofs << "P6\n" << width << " " << height << "\n255\n";
    std::vector<uint8_t> bytes(static_cast<size_t>(width) * height * 3u);
    for (size_t i = 0; i < static_cast<size_t>(width) * height; ++i) {
        bytes[i * 3u + 0u] = toSrgbByte(rgb[i].x, applyTonemap);
        bytes[i * 3u + 1u] = toSrgbByte(rgb[i].y, applyTonemap);
        bytes[i * 3u + 2u] = toSrgbByte(rgb[i].z, applyTonemap);
    }
    ofs.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    return ofs.good() ? Status::success() : Status::error(StatusCode::IoError, "Failed writing PPM pixels");
}

Status writeStepHeatmapPpm(const std::filesystem::path& path,
                           std::span<const uint32_t> steps,
                           uint32_t width, uint32_t height,
                           uint32_t maxScaleSteps)
{
    if (steps.size() < static_cast<size_t>(width) * height) {
        return Status::error(StatusCode::InvalidArgument, "Step buffer smaller than width*height");
    }
    const float invMax = 1.0f / static_cast<float>(std::max(maxScaleSteps, 1u));
    std::vector<Vec3> colors(static_cast<size_t>(width) * height);
    for (size_t i = 0; i < colors.size(); ++i) {
        if (steps[i] == 0u) {
            colors[i] = {0.03f, 0.04f, 0.09f}; // skipped / empty background
        } else {
            colors[i] = turboColormap(static_cast<float>(steps[i]) * invMax);
        }
    }
    return writePpmRgb(path, colors, width, height, /*applyTonemap=*/false);
}

} // namespace cynrm
