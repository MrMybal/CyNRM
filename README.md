<table width="100%">
  <tr>
    <td width="300" align="left" valign="top">
      <a href="docs/TechnicalReference.md">Technical reference</a><br>
      <a href="https://github.com/MrMybal/CyNRM">Repository</a><br><br>
      <sub>README</sub><br>
      <a href="README.md">English</a> · <a href="README.fr.md">Français</a>
    </td>
    <td width="400" align="center" valign="middle">
      <strong>Cy Neural Raymarching</strong><br>
      <sub>C++20 · CPU · Vulkan 1.3 · Slang</sub>
    </td>
    <td width="300" align="right" valign="top">
      <p><sub>Library license</sub><br><a href="LICENSE"><strong>MIT</strong></a></p>
      <p><sub>Version</sub><br><a href="VERSION.md"><strong>0.1.0</strong></a><br><strong>Source build</strong></p>
    </td>
  </tr>
</table>

<h1 align="center">CyNRM</h1>

**CyNRM** turns a volume or signed distance field into a compact model that a renderer can sample along a ray. Use it for clouds, smoke, fire or implicit surfaces in a C++ engine.

> **0.1.0** · A CPU build can bake and render both types of asset. See the [version notes and limitations](VERSION.md) and the [issue tracker](https://github.com/MrMybal/CyNRM/issues).

| Cloud at full resolution | Surface normals of an implicit arch |
|:---:|:---:|
| [![Cloud at full resolution](assets/screenshots/cynrm_cloud_full.png)](assets/screenshots/cynrm_cloud_full.png) | [![Surface normals of an implicit arch](assets/screenshots/cynrm_surface_normals.png)](assets/screenshots/cynrm_surface_normals.png) |

## Choose a rendering path

Start with `cynrm-bake`. It accepts a procedural scene or a raw `CYV3` grid and writes a `.cynrm` file. An occupancy grid lets the renderer skip empty regions before evaluating the network.

- **Volumes.** Integrate density and colour along each ray. Use baked lighting for a fixed scene or change `RaymarchSettings::dynamicLight` to move the sun without rebaking.
- **Surfaces.** Trace the signed distance field to the first hit. The result includes a depth, a world-space normal and a hit mask for the host renderer.
- **Reduced resolution.** Render at half or quarter resolution, reproject history and upsample against depth. Reset history after a camera cut.

---

## Installation

Build from source with a C++20 compiler, CMake 3.23 or newer and Ninja. On Windows, use an x64 Visual Studio developer shell. The CPU path runs without a GPU, Vulkan or Slang.

Use [CyNNL 0.4.2](https://github.com/MrMybal/CyNNL) in a sibling directory. The library also accepts CyNNL 0.4.0 as its minimum version.

## Source, build and required libraries

### Build and test on CPU

Start in an empty directory. If you already have CyNNL, skip its clone and point `CYNNL_DIR` to the existing checkout.

```sh
git clone https://github.com/MrMybal/CyNNL.git
git clone https://github.com/MrMybal/CyNRM.git
cd CyNRM
cmake -S . -B build/cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DCYNNL_DIR=../CyNNL -DCYNRM_ENABLE_VULKAN=OFF
cmake --build build/cpu
ctest --test-dir build/cpu --output-on-failure
```

### Bake a small cloud

```sh
./build/cpu/cynrm-bake --scene cloud --res 32 --backend cpu --preset tiny --steps 4 --batch 256 --output build/cpu/cloud.cynrm
```

The file `build/cpu/cloud.cynrm` exercises the full write path in four steps. For a surface, choose `--scene arch`. Increase the training budget before judging image quality.

### Integrate with your renderer

Link `cynrm::core` for CPU rendering and file I/O, `cynrm::bake` to train assets and `cynrm::vk` for Vulkan. Call `beginFrame(slot)` only after the GPU has finished using that slot.

<details>
<summary><strong>Build the optional Vulkan backend</strong></summary>

Use a Vulkan 1.3 or newer device and driver with the features required by your chosen backend. Put `slangc` on `PATH` or set `CYNNL_SLANGC_PATH` to the executable. The commands below disable automatic compiler downloads.

```sh
cmake -S . -B build/vk -G Ninja -DCMAKE_BUILD_TYPE=Release -DCYNNL_DIR=../CyNNL -DCYNRM_ENABLE_VULKAN=ON -DCYNNL_FETCH_SLANG=OFF
cmake --build build/vk
ctest --test-dir build/vk --output-on-failure
```

By default the library embeds SPIR-V. Set `-DCYNRM_EMBED_SPIRV=OFF` to load shader binaries at runtime.

</details>

---

## License

CyNRM is distributed under the [MIT License](LICENSE). Keep the copyright and permission notices when redistributing the code.

### Libraries and tools

| Component · source | License · terms | Use and scope |
|---|---|---|
| [CyNNL 0.4.2](https://github.com/MrMybal/CyNNL) | [MIT](https://github.com/MrMybal/CyNNL/blob/main/LICENSE) | Neural network runtime on CPU and, optionally, Vulkan. |
| [Vulkan-Headers 1.4.350](https://github.com/MrMybal/CyNNL/tree/main/third_party/vulkan-headers) | [Apache-2.0 OR MIT](https://github.com/MrMybal/CyNNL/blob/main/third_party/vulkan-headers/LICENSE.md) | Vulkan declarations for GPU builds. |
| [volk 1.4.350](https://github.com/MrMybal/CyNNL/tree/main/third_party/volk) | [MIT](https://github.com/MrMybal/CyNNL/blob/main/third_party/volk/LICENSE.md) | Loads Vulkan entry points in GPU builds. |
| [doctest 2.4.11](https://github.com/MrMybal/CyNNL/tree/main/third_party/doctest) | [MIT](https://github.com/MrMybal/CyNNL/blob/main/third_party/doctest/LICENSE.txt) | Test suites only. |
| [Slang 2026.23.1](https://github.com/shader-slang/slang/tree/v2026.23.1) | [Apache-2.0 WITH LLVM-exception](https://github.com/shader-slang/slang/blob/v2026.23.1/LICENSE) | Compiles GPU shaders to SPIR-V at build time. |

## References and links

- [Technical reference, examples and measurements](docs/TechnicalReference.md)
- [Asset format and frame lifecycle](docs/ARCHITECTURE.md)
- [CPU raymarching](include/cynrm/core/raymarch_cpu.hpp)
- [Vulkan session](include/cynrm/vk/session_vk.hpp)
- [Public Slang module](shaders/public/cynrm.slang)
- [CyNNL dependency notices](https://github.com/MrMybal/CyNNL/blob/main/third_party/README.md)
- [Version notes](VERSION.md)
- [Source repository](https://github.com/MrMybal/CyNRM)
- [Issues](https://github.com/MrMybal/CyNRM/issues)
