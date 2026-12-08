// Copyright (c) 2026 CyNRM Contributors
// SPDX-License-Identifier: MIT

#include "cynrm/bake/baker.hpp"
#include "cynrm/core/format.hpp"
#include "cynrm/core/procedural.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>

namespace {

void printUsage() {
    std::printf(
        "cynrm-bake - CyNRM Volumetric & SDF Neural Compressor\n"
        "Usage: cynrm-bake [options]\n"
        "  --scene <cloud|smoke|arch|file.bin>  Input procedural scene or raw CYV3 .bin (default: cloud)\n"
        "  --res <N>                            Procedural grid resolution (default: 128)\n"
        "  --preset <tiny|balanced|ultra>       Network preset (default: balanced)\n"
        "  --backend <auto|gpu|cpu>             Training backend (default: auto)\n"
        "  --steps <N>                          Training iterations (default: 800)\n"
        "  --batch <N>                          Samples per iteration (default: 8192)\n"
        "  --occ-res <32|64>                    OccupancyMajorantGrid3D resolution (default: 32)\n"
        "  --device <substr>                    Optional Vulkan device filter\n"
        "  --output <path.cynrm>                Output .cynrm path (default: out.cynrm)\n"
    );
}

} // namespace

int main(int argc, char** argv) {
    std::string scene = "cloud";
    uint32_t res = 128u;
    std::string outputPath = "out.cynrm";
    cynrm::BakeOptions opts{};
    opts.trainSteps = 800u;
    opts.batchSize = 8192u;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto needVal = [&](const char* name) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", name);
                std::exit(1);
            }
            return argv[++i];
        };

        if (arg == "--help" || arg == "-h") {
            printUsage();
            return 0;
        } else if (arg == "--scene") {
            scene = needVal("--scene");
        } else if (arg == "--res") {
            res = static_cast<uint32_t>(std::strtoul(needVal("--res"), nullptr, 10));
        } else if (arg == "--preset") {
            const std::string p = needVal("--preset");
            if (p == "tiny") opts.preset = cynrm::QualityPreset::Tiny2x16;
            else if (p == "balanced") opts.preset = cynrm::QualityPreset::Balanced2x32;
            else if (p == "ultra") opts.preset = cynrm::QualityPreset::Ultra3x64;
            else {
                std::fprintf(stderr, "Unknown preset: %s\n", p.c_str());
                return 1;
            }
        } else if (arg == "--backend") {
            const std::string b = needVal("--backend");
            if (b == "auto") opts.backend = cynrm::BakeBackend::Auto;
            else if (b == "gpu") opts.backend = cynrm::BakeBackend::Gpu;
            else if (b == "cpu") opts.backend = cynrm::BakeBackend::Cpu;
            else {
                std::fprintf(stderr, "Unknown backend: %s\n", b.c_str());
                return 1;
            }
        } else if (arg == "--steps") {
            opts.trainSteps = static_cast<uint32_t>(std::strtoul(needVal("--steps"), nullptr, 10));
        } else if (arg == "--batch") {
            opts.batchSize = static_cast<uint32_t>(std::strtoul(needVal("--batch"), nullptr, 10));
        } else if (arg == "--occ-res") {
            opts.occupancyGridDim = static_cast<uint32_t>(std::strtoul(needVal("--occ-res"), nullptr, 10));
        } else if (arg == "--device") {
            opts.vkDeviceFilter = needVal("--device");
        } else if (arg == "--output" || arg == "-o") {
            outputPath = needVal("--output");
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
            return 1;
        }
    }

    cynrm::DenseVolume3D volume;
    if (scene == "cloud") {
        std::printf("[cynrm-bake] Generating Cumulus Cloud (%u^3)...\n", res);
        volume = cynrm::generateCumulusCloud(res);
    } else if (scene == "smoke") {
        std::printf("[cynrm-bake] Generating Smoke & Fire Plume (%u^3)...\n", res);
        volume = cynrm::generateSmokeFirePlume(res);
    } else if (scene == "arch") {
        std::printf("[cynrm-bake] Generating Organic Arch SDF (%u^3)...\n", res);
        volume = cynrm::generateOrganicArchSdf(res);
    } else {
        std::printf("[cynrm-bake] Loading raw volume '%s'...\n", scene.c_str());
        auto loadRes = cynrm::loadRawVolumeBin(scene);
        if (!loadRes.ok()) {
            std::fprintf(stderr, "Failed to load volume: %s\n", loadRes.status().message.c_str());
            return 1;
        }
        volume = std::move(loadRes.value());
    }

    std::printf("[cynrm-bake] Baking (%s, steps=%u, batch=%u)...\n",
                cynrm::qualityPresetName(opts.preset), opts.trainSteps, opts.batchSize);

    auto bakeRes = cynrm::bakeVolume(volume, opts);
    if (!bakeRes.ok()) {
        std::fprintf(stderr, "Bake failed: %s\n", bakeRes.status().message.c_str());
        return 1;
    }

    const auto& r = bakeRes.value().report;
    auto saveStatus = cynrm::saveNrmAsset(bakeRes.value().asset, outputPath, opts.compactForInference);
    if (!saveStatus.ok()) {
        std::fprintf(stderr, "Failed to save '%s': %s\n", outputPath.c_str(), saveStatus.message.c_str());
        return 1;
    }

    std::printf(
        "[cynrm-bake] Done -> %s\n"
        "  Backend          : %s (%.1f ms)\n"
        "  Dense FP16 size  : %.2f MiB (%llu bytes)\n"
        "  .cynrm size      : %.2f KiB (%llu bytes)\n"
        "  Compression      : %.1fx\n"
        "  Field PSNR       : %.2f dB (final loss: %.6f)\n"
        "  Empty cells skip : %.1f%% (%u^3 OccupancyMajorantGrid3D)\n",
        outputPath.c_str(),
        r.backendUsed.c_str(), r.trainingTimeMs,
        static_cast<double>(r.denseFp16Bytes) / (1024.0 * 1024.0),
        static_cast<unsigned long long>(r.denseFp16Bytes),
        static_cast<double>(r.cynrmBytes) / 1024.0,
        static_cast<unsigned long long>(r.cynrmBytes),
        r.compressionRatio,
        r.fieldPsnrDb, r.finalLoss,
        r.emptyCellPercent, opts.occupancyGridDim
    );
    return 0;
}
