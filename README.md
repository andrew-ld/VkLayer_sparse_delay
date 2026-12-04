# vkLayer_tuning

A Vulkan explicit layer combining a dynamic VRR frame pacer and a sparse binding cache.

- **Dynamic VRR frame pacer:** Uses `VK_EXT_present_timing`, `VK_KHR_present_id2`, `VK_KHR_present_wait2`, `VK_KHR_calibrated_timestamps`, and 64-bit GPU timestamps to pace VRR scanout automatically (~95–97% GPU busy, BTR/LFC guard bands, Auto JIT wake delay). Passes through untouched when VRR is off or required extensions are missing.
- **Sparse binding cache:** Filters redundant `vkQueueBindSparse` calls, defers and batches unbinds, pools freed sparse `VkDeviceMemory`, and reuses destroyed sparse images and buffers. Turns itself off if the device does not enable `sparseBinding`.

## Build & Install

Requires CMake 3.16+, a C++17 compiler, Vulkan 1.4 headers, and `xxhash.h`.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
cmake --install build --prefix "$HOME/.local"
```

## Usage

Installed:

```sh
export VK_LAYER_PATH="$HOME/.local/share/vulkan/explicit_layer.d"
export VK_INSTANCE_LAYERS=vkLayer_tuning
./game
```

From the build directory:

```sh
export VK_LAYER_PATH="$PWD/build"
export VK_INSTANCE_LAYERS=vkLayer_tuning
./game
```

Disable without changing `VK_INSTANCE_LAYERS`:

```sh
VK_TUNING_DISABLE=1 ./game
```

## Configuration

| Variable | Default | Description |
| --- | --- | --- |
| `VK_TUNING_DISABLE` | `0` | `1` disables the layer completely |
| `VK_TUNING_PACER` | `1` | `0`/`off` disables the VRR frame pacer |
| `VK_TUNING_PACE_MIN_VRR_HZ` | `0` | Override panel min VRR Hz (`0` = auto from DRM/EDID) |
| `VK_TUNING_PACE_SPIN_US` | `350` | Spin tail in µs after sleep (`0` disables spin) |
| `VK_TUNING_PACE_HEADROOM_US` | `0` | Manual compositor headroom in µs (`0` = auto) |
| `VK_TUNING_DEFER_UNBIND` | `1` | Defer sparse unbinds and drop redundant binds |
| `VK_TUNING_RESOURCE_CACHE` | `1` | Reuse destroyed sparse images and buffers |
| `VK_TUNING_RESOURCE_CACHE_MAX` | `512` | Max cached sparse handles |
| `VK_TUNING_QUARANTINE_MB` | `2048` | VRAM budget (MB) for pooled sparse memory |
| `VK_TUNING_RETAINED_MB` | `2048` | VRAM budget (MB) for deferred sparse unbinds |
| `VK_TUNING_LOG` | `1` | Log startup and stats to `stderr` |
| `VK_TUNING_STATS` | `1` | Append stats to `VK_TUNING_STATS_FILE` |
| `VK_TUNING_STATS_FILE` | `/tmp/vkLayer_tuning_stats.log` | Stats log file path |
| `VK_TUNING_STATS_EVERY_FRAMES` | `100` | Presents between stats lines (`0` = exit only) |
