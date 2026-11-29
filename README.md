# VkLayer_sparse_delay

A Vulkan layer for engines that stream sparse (tiled, reserved) resources. It
delays freeing sparse memory, delays destroying sparse resources, and drops
`vkQueueBindSparse` work that would not change the page tables, so a game stops
churning VRAM through allocate / bind / free cycles it does not need.

Only sparse resources and memory that a sparse bind actually touched are
affected; everything else is forwarded untouched. The layer disables itself when
the device was created without the `sparseBinding` feature.

## How it works

* **Quarantine and reuse.** Freed sparse memory goes into a pool keyed by memory
  type, size and flags. A later matching allocation gets the same handle back and
  the driver does neither a free nor an allocation.
* **Resource resurrection.** Destroying a sparse image or buffer retires it into
  a cache keyed by its create info; creating an identical one returns the same
  handle.
* **Bind coalescing and deferred unbinds.** A bind that matches the current
  binding, or that rebinds a block the layer recycled, is removed from the batch.
  An unbind leaves the tiles mapped, bounded by a budget.

## Configuration

| Variable | Default | Meaning |
| --- | --- | --- |
| `SPARSE_DELAY_DISABLE` | unset | `1` makes the layer a pure pass-through |
| `SPARSE_DELAY_DEFER_UNBIND` | `1` | keep unbound tiles mapped and drop redundant rebinds |
| `SPARSE_DELAY_RESOURCE_CACHE` | `1` | resurrect identical destroyed sparse resources |
| `SPARSE_DELAY_RESOURCE_CACHE_MAX` | `512` | retired resources kept alive |
| `SPARSE_DELAY_QUARANTINE_MB` | `2048` | budget for freed sparse memory kept for reuse |
| `SPARSE_DELAY_RETAINED_MB` | `2048` | budget for tiles kept mapped after an unbind |
| `SPARSE_DELAY_LOG` | `1` | configuration and statistics on stderr |
| `SPARSE_DELAY_STATS` | `1` | append the statistics line to the stats file |
| `SPARSE_DELAY_STATS_FILE` | `/tmp/sparse_delay_stats.log` | where statistics are appended |
| `SPARSE_DELAY_STATS_EVERY_FRAMES` | `100` | presents between statistics lines, `0` only at device exit |

### Install and enable

```sh
cmake --install build --prefix "$HOME/.local"
export VK_LAYER_PATH="$HOME/.local/share/vulkan/explicit_layer.d"
export VK_INSTANCE_LAYERS=VK_LAYER_SPARSE_DELAY_deferred
./game
```
