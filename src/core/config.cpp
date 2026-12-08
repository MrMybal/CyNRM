// Copyright (c) 2026 CyNRM Contributors
// SPDX-License-Identifier: MIT

#include "cynrm/core/config.hpp"

#include <cmath>

namespace cynrm {

CameraParams CameraParams::lookAt(const Vec3& eye, const Vec3& target,
                                  const Vec3& worldUp, float fovYDeg,
                                  float aspectRatio,
                                  float zNear, float zFar) noexcept {
    CameraParams cam{};
    cam.origin = eye;
    cam.forward = normalize(target - eye);
    cam.right = normalize(cross(cam.forward, worldUp));
    cam.up = cross(cam.right, cam.forward);

    constexpr float kDegToRad = 3.14159265358979323846f / 180.0f;
    cam.tanHalfFovY = std::tan(0.5f * fovYDeg * kDegToRad);
    cam.aspect = std::max(aspectRatio, 1e-4f);
    cam.nearPlane = zNear;
    cam.farPlane = zFar;

    const float invX = 1.0f / (cam.tanHalfFovY * cam.aspect);
    const float invY = 1.0f / cam.tanHalfFovY;
    const float zScale = zFar / std::max(zFar - zNear, 1e-6f);
    const float zBias = -(zNear * zFar) / std::max(zFar - zNear, 1e-6f);

    const Vec3 r = cam.right * invX;
    const Vec3 u = cam.up * invY;
    const Vec3 f = cam.forward;

    // Column-major: m[col * 4 + row]
    cam.viewProj.m = {
        r.x, u.x, f.x * zScale, f.x,
        r.y, u.y, f.y * zScale, f.y,
        r.z, u.z, f.z * zScale, f.z,
        -dot(eye, r), -dot(eye, u), -dot(eye, f) * zScale + zBias, -dot(eye, f)
    };
    cam.prevViewProj = cam.viewProj;
    return cam;
}

cynnl::NetworkConfig makeNetworkConfig(NrmMode mode,
                                       QualityPreset preset,
                                       bool viewDependent,
                                       uint64_t seed) {
    cynnl::NetworkConfig cfg{};
    cfg.seed = seed;
    cfg.networkCount = 1;

    uint32_t numLevels = 8;
    uint32_t baseRes = 8;
    float perLevelScale = 1.45f;
    uint32_t log2HashmapSize = 13;
    uint32_t hiddenWidth = 32;
    uint32_t hiddenLayers = 2;

    switch (preset) {
    case QualityPreset::Tiny2x16:
        numLevels = 6;
        baseRes = 8;
        perLevelScale = 1.45f;
        log2HashmapSize = 12; // 4096 entries/level -> ~175 KiB .cynrm (~96x vs 128^3 FP16)
        hiddenWidth = 16;
        hiddenLayers = 2;
        break;
    case QualityPreset::Balanced2x32:
        numLevels = 8;
        baseRes = 8;
        perLevelScale = 1.45f;
        log2HashmapSize = 13; // 8192 entries/level -> ~340 KiB .cynrm (~50x vs 128^3 FP16)
        hiddenWidth = 32;
        hiddenLayers = 2;
        break;
    case QualityPreset::Ultra3x64:
        numLevels = 10;
        baseRes = 8;
        perLevelScale = 1.38f;
        log2HashmapSize = 14; // 16384 entries/level -> high detail (~130x vs 256^3 FP16)
        hiddenWidth = 64;
        hiddenLayers = 3;
        break;
    }

    auto hashGrid = cynnl::EncodingConfig::makeHashGrid3D(
        numLevels, /*featuresPerLevel=*/2u, baseRes, perLevelScale, log2HashmapSize);

    if (mode == NrmMode::Volumetric && viewDependent) {
        cynnl::EncodingSlice posSlice{0u, hashGrid};
        cynnl::EncodingSlice dirSlice{3u, cynnl::EncodingConfig::makeSphericalHarmonics(2u, true)};
        cfg.encoding = cynnl::EncodingConfig::makeComposite(6u, {posSlice, dirSlice}, true);
    } else {
        cfg.encoding = hashGrid;
    }

    cfg.mlp.hiddenWidth = hiddenWidth;
    cfg.mlp.hiddenLayers = hiddenLayers;
    cfg.mlp.outputDim = (mode == NrmMode::Volumetric) ? 4u : 1u;
    cfg.mlp.hiddenActivation = cynnl::Activation::ReLU;
    cfg.mlp.outputActivation = cynnl::Activation::None;
    cfg.mlp.useBias = true;

    cfg.loss = (mode == NrmMode::Volumetric) ? cynnl::LossType::RelativeL2 : cynnl::LossType::L1;
    cfg.lossEpsilon = 2e-2f;
    cfg.optimizer.type = cynnl::OptimizerType::Adam;
    cfg.optimizer.learningRate = 1.5e-2f;
    cfg.optimizer.encodingLearningRate = 2.0e-2f;
    cfg.optimizer.beta1 = 0.9f;
    cfg.optimizer.beta2 = 0.99f;
    cfg.optimizer.epsilon = 1e-15f;
    cfg.optimizer.weightDecay = 1e-6f;
    cfg.optimizer.lossScale = 128.0f;

    cfg.ema.enabled = true;
    cfg.ema.decay = 0.985f;
    cfg.ema.biasCorrectedWarmup = true;
    return cfg;
}

} // namespace cynrm
