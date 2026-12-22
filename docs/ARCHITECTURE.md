# CyNRM Architecture & Specification

## 1. CMake Tree

```text
CyNRM/
├── CMakeLists.txt
├── LICENSE                                  # MIT License
├── README.md
├── .github/workflows/ci.yml                 # Headless CPU CI (-DCYNRM_ENABLE_VULKAN=OFF)
├── cmake/
│   ├── ImportCyNNL.cmake                    # add_subdirectory(../CyNNL) or find_package(CyNNL 0.4 CONFIG)
│   └── FetchDeps.cmake                      # MIT doctest (reuses CyNNL bundled doctest offline)
├── docs/
│   └── ARCHITECTURE.md
├── include/cynrm/
│   ├── core/
│   │   ├── types.hpp                        # Vec/Mat/Aabb/Ray, NrmMode, QualityPreset, Camera, Params
│   │   ├── occupancy_grid.hpp               # OccupancyMajorantGrid3D (32^3/64^3, 1B/voxel, conservative DDA)
│   │   ├── lighting.hpp                     # Dynamic light of Mode 1 (light grid, scattering formula)
│   │   ├── format.hpp                       # .cynrm v1 binary format (64B header + CRC32 + META/OCCG/CYNN)
│   │   ├── procedural.hpp                   # DenseVolume3D + Cumulus Cloud / Smoke+Fire / Organic Arch SDF
│   │   ├── raymarch_cpu.hpp                 # Reference CPU raymarcher (Dense GT + CpuNrmSession, PSNR/SSIM, PPM)
│   │   └── config.hpp                       # Preset network configs (Tiny 2x16, Balanced 2x32, Ultra 3x64)
│   ├── bake/
│   │   └── baker.hpp                        # CPU + GPU volumetric/SDF baker & compressor
│   └── vk/
│       ├── shader_source.hpp                # IShaderBinarySource + SpirvLibrary (CYNRM_EMBED_SPIRV=OFF)
│       └── session_vk.hpp                   # VkNrmSession (cynnlEvalInline BDA, FP16/DP4a/CoopVec, Early-Z, Temporal)
├── shaders/
│   ├── public/
│   │   └── cynrm.slang                      # Public Slang module (DDA, Beer-Lambert, HG phase, Over-Relaxed SDF)
│   └── kernels/
│       ├── nrm_volumetric.slang             # Mode 1 compute shader (FP16 / DP4a / CoopVec via BDA)
│       ├── nrm_sun_depth.slang              # Mode 1 dynamic light: density integrated towards the sun
│       ├── nrm_temporal_upsample.slang      # Reprojection + Depth-Aware Bilateral Upsample + Early-Z Composite
│       └── nrm_surface.slang                # Mode 2 compute shader (Over-Relaxed Sphere Trace + G-Buffer)
├── src/
│   ├── core/
│   │   ├── config.cpp
│   │   ├── occupancy_grid.cpp
│   │   ├── format.cpp
│   │   ├── lighting.cpp
│   │   ├── procedural.cpp
│   │   └── raymarch_cpu.cpp
│   ├── bake/
│   │   ├── baker_cpu.cpp
│   │   ├── baker_gpu.cpp                    # Compiled when CYNRM_ENABLE_VULKAN=ON
│   │   ├── training_samples.hpp/.cpp        # Training samples and field PSNR of both bakers (private)
│   │   └── main_cli.cpp                     # CLI: cynrm-bake
│   └── vk/
│       ├── CMakeLists.txt
│       ├── programs.inc
│       ├── shader_source.cpp
│       └── session_vk.cpp
├── tests/
│   ├── common/
│   │   └── test_assets.hpp                  # Volumes and networks with known values
│   ├── cpu/
│   │   ├── main.cpp
│   │   ├── test_asset_validation.cpp
│   │   ├── test_cpu_session.cpp
│   │   ├── test_dynamic_light.cpp
│   │   ├── test_format_and_grid.cpp
│   │   ├── test_occupancy_dda.cpp
│   │   ├── test_raymarch_and_bake_cpu.cpp
│   │   ├── test_surface_march.cpp
│   │   ├── test_training_samples.cpp
│   │   └── test_volumetric_march.cpp
│   └── vulkan/
│       ├── CMakeLists.txt
│       ├── main.cpp
│       ├── test_host.hpp
│       ├── test_vulkan_nrm.cpp
│       └── test_vulkan_session.cpp
└── bench/
    ├── CMakeLists.txt
    └── main_bench.cpp                       # Compression, 1080p/1440p Full/Half/Quarter, Skip ON/OFF, PPM dumps
```

## 2. `.cynrm` Binary Format Specification (v1)

Little-endian, zero Vulkan dependency, strict bounds and IEEE 802.3 CRC32 verification:

- **Header (`CynrmFileHeader`, 64 bytes)**:
  - `magic[8]` = `"CYNRM\0\r\n"`
  - `formatVersion` = `1`
  - `mode` (`0 = Volumetric`, `1 = Surface`)
  - `sectionCount` (`3`: `META`, `OCCG`, `CYNN`)
  - `headerSize` = `64`
  - `totalFileSize` (`uint64_t`)
  - `payloadCrc32` (CRC32 over `[headerSize .. totalFileSize)`)
  - `headerCrc32` (CRC32 over `[0 .. 36)`)
  - `reserved[24]` (must be 0)
- **Section Table (`sectionCount * 32` bytes, `CynrmSectionEntry`)**:
  - `tag[4]`, `flags`, `offset` (64-byte aligned), `byteSize`, `crc32`, `reserved`
- **Sections**:
  1. `META`: POD `CynrmMetaPayload` (AABB min/max, `VolumetricParams`, `SurfaceParams`, `QualityPreset`, dense reference dimensions/channels/bytes, output scaling factors).
  2. `OCCG`: `OccupancyMajorantGrid3D` header (`dimX, dimY, dimZ`, `mode`, `maxValueScale`, `emptyCellCount`) + `dimX * dimY * dimZ` conservative `uint8_t` majorants (32 KiB for 32^3, 256 KiB for 64^3).
  3. `CYNN`: Embedded `.cynnl` payload produced by `cynnl::serializeNetwork()` (FP16 + FP32 + Encoding + EMA weights).
- **Validation**: besides the CRC32, a file is refused when its box is not finite, empty or inverted, when a parameter of its mode is out of range, or when its network does not have the inputs and outputs of the mode. `NrmAsset::invalidReason()` gives the reason.

## 3. `OccupancyMajorantGrid3D` Conservative Empty-Space Accelerator

- Resolution `32^3` (32 KiB) or `64^3` (256 KiB), **1 byte/voxel** (`uint8_t`).
- **Mode 1 (Volumetric)**:
  - Stores conservative **upper bound** of extinction density per macro-cell (dilated by 1 voxel of the source grid to cover trilinear interpolation footprint + quantization rounded **up** with `ceil`):
    - `q = 0` iff the macro-cell is strictly empty (`maxSigma <= threshold`).
    - `q = clamp(ceil(maxSigma / scale * 255.0), 1, 255)` otherwise.
  - Guarantee: `dequant(q) >= trueMaxSigma` everywhere -> **0 false negatives** during Amanatides-Woo 3D DDA traversal.
- **Mode 2 (Surface)**:
  - Stores conservative **lower bound** of positive distance to the zero-isosurface (`minDist` over cell corners & interior minus half-voxel safety margin, quantized **down** with `floor`):
    - `q = 0` means the macro-cell may contain or be adjacent to the surface -> enter Neural Sphere Tracing.
    - `q > 0` means the entire cell is strictly outside the surface by at least `dequant(q) > 0` -> skip cell immediately!
- **Skip distances** (both modes, derived when a grid is built or loaded, not stored in `.cynrm`): 1 byte per cell, the distance to the nearest cell that must be marched, in cells along the farthest axis.
  - From a cell of skip distance `n > 0` the ray leaves all the cells less than `n` cells away in one step: a hollow `64^3` volume takes about 2 grid reads per ray instead of 77.
  - `skipDistances()` is what `VkNrmSession` uploads; `CynrmDda` (`cynrm.slang`) is the shader mirror of `traverseDda()`.

## 4. Light of the Volumes (Mode 1)

- **Baked (default)**: channels 1..3 of the network hold the scattered radiance, light included. `sunColor`, `ambientColor` and `powderStrength` of the asset describe the light of the bake; changing them has no effect on the image.
- **Dynamic** (`RaymarchSettings::dynamicLight`): only the density of the network is used and the light is computed from a `VolumetricLight` that may change every frame. `bakedLight(asset.volumetric)` is the light of the bake.
  - The density is sampled once on a `32^3` grid. For each render it is integrated from every node towards the sun (`nrm_sun_depth` on the GPU, `buildSunDepth()` on the CPU); a sample of the march reads this optical depth and applies `scatteredLight()`, the formula `generateCumulusCloud()` bakes.
  - Emission is part of the baked radiance: a fire lit this way shows its smoke only.
  - `VkNrmSession` needs `VkNrmSessionCreateInfo::dynamicLighting = true`. The `.cynrm` files do not change.

## 5. `CyNNL 0.4.0` `cynnlEvalInline` BDA Integration

- `VkNrmSession` creates `cynnl::vk::VkNetwork` with `VkNetworkCreateInfo::deviceAddressBuffers = true`.
- Retrieves `InlineEvalDesc` (`makeInlineEvalDesc`) and `InlineInferAddresses` (`inlineInferAddresses`, 88 bytes of 64-bit `VkDeviceAddress` pointers) and uploads a single compact `NrmInlineUniform` buffer (or push-constant/storage block).
- Inside `nrm_volumetric.slang` and `nrm_surface.slang`, compiled with `-profile spirv_1_6 -fvk-use-scalar-layout -fvk-use-entrypoint-name`:
  - **FP16 variant**: `import cynnl;` -> `cynnlEvalInline(desc, 0u, netAddrs, inVec, outVec)`.
  - **CoopVec variant** (`-capability spvCooperativeVectorNV`): `import cynnl; import cynnl_inline_eval_coopvec;` -> `cynnlEvalInline(desc, 0u, netAddrs, inVec, outVec)` (automatically takes Tensor Core CoopVec when `CYNNL_INLINE_FLAG_COOPVEC_READY` is set, else FP16).
  - **DP4a variant** (`-capability sm_6_4`): `cynnlEvalInlineDp4a(...)` directly over `CynnlArrayAt` / `CynnlBytesAt` from `CynnlInlineAddresses`.
- Every sample along the ray is evaluated **entirely in registers inside the raymarch loop**, with zero intermediate VRAM round-trips!

## 6. Renders and Frames (`VkNrmSession`)

- `beginFrame(slot)` starts a frame, once the GPU is done with the previous frame of the same slot. Up to `maxRendersPerFrame` renders may then be recorded (8 by default), each with its own camera and settings.
- The renders of a session share its output buffers (use or copy one result before recording the next) and its temporal history (a view at a reduced `resolutionScale` needs its own session).
- Each `record*` call starts with a barrier on the work recorded before it on the queue. The barrier after the render, before the outputs are read, is the host's.
- The temporal history is dropped when the size of the image changes. Call `resetTemporalHistory()` for a camera cut.
