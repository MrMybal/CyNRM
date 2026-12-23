# CyNRM — Cy Neural Raymarching

[Source version 0.1.0](CMakeLists.txt) · [GitHub](https://github.com/MrMybal/CyNRM) · [License](LICENSE)

**CyNRM** is a standalone, engine-agnostic, MIT-licensed, real-time **Neural Raymarching** library built on **CyNNL 0.4.0** (`../CyNNL`) in **100% C++20 + Slang + Vulkan 1.3/1.4**, with a CPU/GPU volumetric & SDF neural baker (`cynrm::bake` / `cynrm-bake`) and CPU-only headless CI support.

It accelerates the two core real-time neural raymarching workloads using a conservative **`OccupancyMajorantGrid3D` (3D Amanatides-Woo DDA)**, **Blue-Noise / IGN temporal jitter**, **Half/Quarter-Resolution Temporal Reprojection + Depth-Aware Bilateral Upsampling**, **Early-Z scene depth clipping**, and in-register **`CyNNL 0.4.0` `cynnlEvalInline` via `VK_KHR_buffer_device_address` (`CynnlInlineAddresses`)**:

1. **Mode 1 — `NeuralVolumetrics`**: **40×–90×** compression vs dense `128³` FP16 4-channel volumes (**137×–723×** vs `256³` FP16) using `MultiResHashGrid3D + Tiny MLP` predicting extinction density $\sigma(p)$ + albedo/emission + pre-integrated multi-octave multiple scattering (no secondary shadow marches needed; renders at **0.43–0.53 ms at 1080p** and **0.70–0.79 ms at 1440p** on RTX 3090).
   The baked light can be replaced by a **dynamic light** computed from the density alone (`RaymarchSettings::dynamicLight`: sun direction, sun and ambient colours, powder), for example for a day cycle.
2. **Mode 2 — `NeuralSurfaceRaymarch`**: Accelerated **Over-Relaxed Sphere Tracing** ($\omega \in [1.0, 1.6]$ with Keinert et al. safe rollback), `OccupancyMajorantGrid3D` empty-space skipping, Early-Z depth clipping, secant/bisection refinement, and 4-point tetrahedral normals outputting G-Buffer data (`hitDepth`, `worldNormal`, `hitMask`).

---

## Architecture & CMake Targets

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full `.cynrm` v1 binary specification, `OccupancyMajorantGrid3D` zero-false-negative math, and `cynnlEvalInline` BDA integration.

- `cynrm_core` (`cynrm::core`): Pure C++20, zero Vulkan dependency, links `cynnl::core`. Includes `.cynrm` serializer/deserializer (IEEE 802.3 CRC32), `OccupancyMajorantGrid3D` + DDA, procedural 3D generators (Cumulus Cloud with multi-octave pre-integrated multiple scattering, Smoke & Fire plume, Organic Arch / Gyroid SDF, raw `CYV3` `.bin` I/O), CPU reference raymarcher (dense GT & `CpuNrmSession`), PSNR/SSIM metrics, and `.ppm` writers.
- `cynrm_vk` (`cynrm::vk`): C++20 + Vulkan 1.3/1.4 + Slang (`-profile spirv_1_6 -fvk-use-scalar-layout -fvk-use-entrypoint-name`). Non-owning `VkNrmSession` using `cynnl::vk::VkContext`, `cynnlEvalInline` via BDA (`FP16`, `DP4a`, `CoopVec`), temporal reprojection + depth-aware bilateral upsampling, Early-Z composition, `SpirvLibrary` (`CYNRM_EMBED_SPIRV=OFF` supported), and public Slang module `shaders/public/cynrm.slang`.
- `cynrm_bake` (`cynrm::bake`) & CLI `cynrm-bake`: Active-voxel weighted neural trainer & compressor (`--backend auto|gpu|cpu`).
- `cynrm-tests-cpu`, `cynrm-tests-vulkan`, `cynrm-bench`.

---

## Building

### Full Vulkan 1.3/1.4 + Slang Build
```bash
cmake -S . -B build/vk-release -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCYNNL_DIR=../CyNNL \
  -DCYNRM_ENABLE_VULKAN=ON
cmake --build build/vk-release
```

### CPU-Only Headless CI Build (Zero Vulkan / Zero GPU)
```bash
cmake -S . -B build/cpu-release -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCYNNL_DIR=../CyNNL \
  -DCYNRM_ENABLE_VULKAN=OFF
cmake --build build/cpu-release
./build/cpu-release/cynrm-tests-cpu
```

### External SPIR-V (`CYNRM_EMBED_SPIRV=OFF`) & Installed CyNNL
```bash
cmake -S . -B build/vk-noembed -G Ninja \
  -DCYNRM_ENABLE_VULKAN=ON \
  -DCYNRM_EMBED_SPIRV=OFF \
  -DCYNRM_USE_INSTALLED_CYNNL=ON
```
At runtime, load `<build>/src/vk/spirv/*.spv` via `cynrm::vk::SpirvLibrary::loadDirectory(...)` and pass it in `VkNrmSessionCreateInfo::shaderSource`.

---

## CLI Usage

```bash
# Bake a 128^3 procedural cumulus cloud into a ~414 KiB .cynrm asset on GPU
./build/vk-release/cynrm-bake --scene cloud --res 128 --preset balanced --backend auto --steps 700 -o cloud.cynrm

# Run full benchmarks and dump 6 verification .ppm renders
./build/vk-release/bench/cynrm-bench --device "RTX 3090" --res 128 --steps 600 --dump-images bench_dumps/rtx3090
```

---

## Verified Test Results

| Test Suite | Target / Device | Result | Key Metrics |
|---|---|---|---|
| `cynrm-tests-cpu` | CPU-only (`CYNRM_ENABLE_VULKAN=OFF`) | **24/24 tests, 31,382/31,382 assertions PASS** | Zero DDA false negatives, CRC32 integrity, refusal of invalid parameters, transmittance $T \in [0, 1]$, sampling of the whole ray, Early-Z, no surface missed by Over-Relaxation, dynamic light, CPU bake parity |
| `cynrm-tests-vulkan` | **NVIDIA GeForce RTX 3090** | **11/11 tests, 5,929/5,929 assertions PASS** | CPU-vs-GPU parity: FP16 **92.28 dB**, DP4a **64.06 dB**, CoopVec **87.80 dB**; Cloud vs GT **46.37 dB** (SSIM 0.9947); SmokeFire vs GT **46.27 dB** (SSIM 0.9987); Surface CoopVec **30.77 dB** (SSIM 0.9884) + external `SpirvLibrary` |
| `cynrm-tests-vulkan` | **AMD Radeon(TM) Graphics** | **11/11 tests, 5,923/5,923 assertions PASS** | CPU-vs-GPU parity: FP16 **92.28 dB**, DP4a **67.29 dB**; Cloud vs GT **46.42 dB** (SSIM 0.9947); SmokeFire vs GT **47.34 dB** (SSIM 0.9988); Surface FP16 **44.35 dB** (SSIM 0.9994) |

The GPU bakes of these tests are not reproducible bit for bit: the figures move by 1 to 2 dB from one run to the next (up to 5 dB for the surface).

---

## Benchmarks

Measured on the first version of CyNRM (commit `628c5cd`), before the long skips through empty space and the change of the volumetric step.

### 1. Volumetric Compression (Cumulus Cloud vs Dense FP16 4-Channel Grid)

| Preset | `.cynrm` Size | Compression vs `128³` FP16 (16 MiB) | Compression vs `256³` FP16 (128 MiB) | Field PSNR | Empty Cells Skipped (`32³`) |
|---|---:|---:|---:|---:|---:|
| **Tiny `2×16`** | **181.3 KiB** | **90.4×** | **722.9×** | 32.21 dB | 87.9% |
| **Balanced `2×32`** | **414.0 KiB** | **39.6×** | **316.6×** | 33.29 dB | 87.9% |
| **Ultra `3×64`** | **954.8 KiB** | **17.2×** | **137.3×** | 34.13 dB | 87.9% |

### 2. Mode 1 `NeuralVolumetrics` — NVIDIA GeForce RTX 3090 (steps = 24, Empty-Space Skip ON)

| Resolution | Preset | Backend (`cynnlEvalInline` BDA) | Full-Res (ms) | Half-Res + Temporal (ms) | Quarter-Res + Temporal (ms) |
|---|---|---|---:|---:|---:|
| **1080p** | Tiny `2×16` | **CoopVec** | 6.346 | **1.114** | **0.428** |
| **1080p** | Tiny `2×16` | FP16 | 4.235 | 1.271 | 0.593 |
| **1080p** | Tiny `2×16` | DP4a | 4.426 | 1.428 | 0.628 |
| **1080p** | Balanced `2×32` | **CoopVec** | **4.150** | **1.274** | **0.527** |
| **1080p** | Balanced `2×32` | FP16 | 7.036 | 1.826 | 0.983 |
| **1080p** | Balanced `2×32` | DP4a | 6.049 | 1.943 | 0.866 |
| **1080p** | Ultra `3×64` | **CoopVec** | 12.691 | 2.966 | **1.183** |
| **1080p** | Ultra `3×64` | FP16 | 30.619 | 10.983 | 3.049 |
| **1080p** | Ultra `3×64` | DP4a | 32.074 | 9.229 | 2.897 |
| **1440p** | Tiny `2×16` | **CoopVec** | 7.718 | 2.167 | **0.703** |
| **1440p** | Balanced `2×32` | **CoopVec** | 15.572 | 2.419 | **0.791** |
| **1440p** | Ultra `3×64` | **CoopVec** | 21.791 | 5.605 | **1.588** |

**Visual Fidelity vs Dense `128³` Ground Truth (`640×360`, Balanced `2×32`)**:
- `cynrm_cloud_full.ppm`: **PSNR = 50.66 dB**, **SSIM = 0.9977** (avg 0.70 MLP steps/px)
- `cynrm_cloud_quarter_temporal.ppm` (16-frame temporal bilateral): **PSNR = 44.44 dB**, **SSIM = 0.9946** (0.05 effective MLP steps/full-px)

### 3. Empty-Space Skipping Speedup (`1080p` Full-Res, Balanced `2×32` CoopVec, RTX 3090)

| Configuration | GPU Time | Avg MLP Steps / Pixel | Gain |
|---|---:|---:|---:|
| Empty-Space Skip **OFF** | 17.487 ms | 6.51 | 1.00× |
| Empty-Space Skip **ON** (`32³` DDA) | **5.074 ms** | **0.64** | **3.45× faster (90.1% fewer MLP steps)** |

### 4. Mode 2 `NeuralSurfaceRaymarch` (`1080p`, Balanced `2×32` Organic Arch SDF, RTX 3090)

| Backend (`cynnlEvalInline` BDA) | Vanilla Sphere Trace (ms / steps) | Over-Relaxed + Empty-Space Skip (ms / steps) | Speedup |
|---|---:|---:|---:|
| **CoopVec** | 19.552 ms (5.0 steps) | **12.127 ms (2.9 steps)** | **1.61×** |
| **FP16** | 46.383 ms (5.0 steps) | **25.378 ms (2.9 steps)** | **1.83×** |
| **DP4a** | 44.272 ms (4.9 steps) | **21.889 ms (2.9 steps)** | **2.02×** |

### 5. Mode 1 `NeuralVolumetrics` — AMD Radeon(TM) Integrated Graphics (2-CU RDNA iGPU, Wave64)

| Resolution | Preset | Backend (`cynnlEvalInline` BDA) | Full-Res (ms) | Half-Res + Temporal (ms) | Quarter-Res + Temporal (ms) |
|---|---|---|---:|---:|---:|
| **1080p** | Tiny `2×16` | FP16 | 368.658 | 123.073 | 37.522 |
| **1080p** | Tiny `2×16` | **DP4a** | 406.468 | 111.146 | **33.013** |
| **1080p** | Balanced `2×32` | FP16 | 848.090 | 236.438 | 66.585 |
| **1080p** | Balanced `2×32` | **DP4a** | 521.062 | 145.637 | **44.022** |
| **1080p** | Ultra `3×64` | **DP4a** | 1405.833 | 372.112 | **102.827** |
| **1440p** | Tiny `2×16` | **DP4a** | 605.568 | 168.786 | **50.053** |
| **1440p** | Balanced `2×32` | **DP4a** | 814.924 | 222.494 | **65.782** |

---

## License

MIT License — see [LICENSE](LICENSE). Zero proprietary, GPL, or LGPL dependencies.
