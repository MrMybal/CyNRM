# CyNRM 0.1.0

[English](VERSION.md) · [Français](VERSION.fr.md) · [README](README.md) · [MIT](LICENSE)

The [CMake project](CMakeLists.txt) declares source version **0.1.0**. The notes below cover the current source tree.

## Changes since the initial implementation

- Volumetric sampling covers the entire ray within `maxSteps`. Empty cells can be crossed in longer jumps.
- Dynamic lighting can use density alone. Over-relaxed surface tracing checks a proposed step before advancing.
- A frame can contain several renders with separate parameters. A resolution change clears temporal history.
- The loader rejects invalid asset parameters. CPU sessions use the network supplied by the caller.

## Integration limits

Renders in one `VkNrmSession` share output buffers and temporal history. Consume or copy each output before recording the next one. Use `resetTemporalHistory()` when changing cameras. GPU training results can vary between runs.

See the [technical reference](docs/TechnicalReference.md) for examples and the [issue tracker](https://github.com/MrMybal/CyNRM/issues) for current reports.
