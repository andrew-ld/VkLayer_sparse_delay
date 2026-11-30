# VkLayer_sparse_delay

A Vulkan layer (`VK_LAYER_SPARSE_DELAY_deferred`) for programs that stream
sparse (tiled) images and buffers.

Streaming games often allocate memory, bind tiles, unbind them, and free the
memory over and over. This layer sits between the program and the driver to cut
down on that churn:

- It drops `vkQueueBindSparse` calls that would bind a tile to the same memory
  and offset it already has.
- It leaves unbound tiles mapped for a while instead of unmapping them right
  away. If the program binds the same tile back, nothing has to be sent to the
  driver.
- When held tiles pass the memory limit, it unmaps a large chunk at once and
  merges neighboring tiles into fewer driver calls, instead of unmapping a few
  bytes at a time.
- It keeps freed sparse memory in a pool and hands it back on the next matching
  allocation.
- It keeps destroyed sparse images and buffers around and hands them back when
  the program asks for the same kind again.

Only sparse resources and memory touched by a sparse bind are handled.
Everything else goes straight to the driver. If a device is created without
`sparseBinding`, the layer turns itself off.

## How it works

### Delayed unbinds and batched release

Each tracked sparse buffer or single-aspect sparse image keeps a small table of
what is currently mapped to each tile.

- If a bind matches what is already mapped, it is dropped. If every bind in a
  call is dropped and there are no fences, semaphores, or extra structures on
  the call, the driver call is skipped.
- When a tile is unbound (`VK_NULL_HANDLE`), the layer leaves it mapped and
  adds it to a list of held tiles.
- Once held tiles grow past `SPARSE_DELAY_RETAINED_MB`, the layer does not
  unmap just enough to get back under the limit. Instead, it unmaps a batch
  down to a lower mark (`limit - min(limit / 8, 256 MB)`). While only slightly
  over the limit, it waits until at least `min(limit / 32, 32 MB)` of finished
  tiles are ready, unless held memory passes `limit + min(limit / 8, 256 MB)`.
- Before calling the driver to unmap, neighboring buffer pages and neighboring
  image tiles in the same row are joined into single bind ranges.
- A fence guards every release so the layer does not free memory or destroy
  resources before the driver finishes unmapping them.

### Memory pool

When the program frees memory that was used in a sparse bind, the layer holds
it instead of calling `vkFreeMemory` right away.

- Reusable allocations are put in a pool keyed by memory type, flags, and size.
  A matching `vkAllocateMemory` gets the old handle back without touching the
  driver.
- When held memory passes `SPARSE_DELAY_QUARANTINE_MB`, old entries that the
  GPU is done with are freed in a batch down to `limit - min(limit / 8, 256 MB)`.
- Allocations that cannot be pooled (such as dedicated or imported memory) are
  freed as soon as the GPU is done with them and no tile still points to them.
- If the driver returns out-of-memory on an allocation, the layer frees ready
  pooled memory and tries the allocation again.

### Reusing images and buffers

When an unmapped sparse image or buffer is destroyed, the layer keeps the handle
in a small table (up to `SPARSE_DELAY_RESOURCE_CACHE_MAX` entries) keyed by its
create parameters. A later `vkCreateImage` or `vkCreateBuffer` with the same
parameters gets that handle back.

### GPU safety and locking

Nothing is reused or freed until the GPU has finished using it. The layer tracks
submits per queue, places an empty fence submit when it needs a checkpoint, and
checks fence status without blocking. Queues that cannot be checked safely do
not recycle memory.

Device and queue lookups avoid taking the main device lock, steady-state
`vkQueueBindSparse` calls use a shared lock with per-resource spinlocks, and
common counters are split across cache lines so threads rarely stall each other.

## Building and installing

You need CMake 3.16 or newer, a C++17 compiler, the Vulkan headers, and
`xxhash.h` (`libxxhash-dev` on Debian and Ubuntu). XXH3 is compiled in from the
header, so `libxxhash` is not needed at runtime.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
cmake --install build --prefix "$HOME/.local"
```

To run a program with the installed layer:

```sh
export VK_LAYER_PATH="$HOME/.local/share/vulkan/explicit_layer.d"
export VK_INSTANCE_LAYERS=VK_LAYER_SPARSE_DELAY_deferred
./game
```

Or run straight from the build directory without installing:

```sh
export VK_LAYER_PATH="$PWD/build"
export VK_INSTANCE_LAYERS=VK_LAYER_SPARSE_DELAY_deferred
./game
```

To turn the layer off while leaving `VK_INSTANCE_LAYERS` set:

```sh
SPARSE_DELAY_DISABLE=1 ./game
```

## Configuration

Set these environment variables before starting the program:

| Variable | Default | Meaning |
| --- | --- | --- |
| `SPARSE_DELAY_DISABLE` | `0` | `1` turns the layer into a plain pass-through |
| `SPARSE_DELAY_DEFER_UNBIND` | `1` | keep unbound tiles mapped and drop repeat binds |
| `SPARSE_DELAY_RESOURCE_CACHE` | `1` | reuse destroyed sparse images and buffers |
| `SPARSE_DELAY_RESOURCE_CACHE_MAX` | `512` | max destroyed resources kept for reuse |
| `SPARSE_DELAY_QUARANTINE_MB` | `2048` | VRAM limit (MB) for held freed sparse memory |
| `SPARSE_DELAY_RETAINED_MB` | `2048` | VRAM limit (MB) for tiles left mapped after unbind |
| `SPARSE_DELAY_LOG` | `1` | print startup and stats lines to `stderr` |
| `SPARSE_DELAY_STATS` | `1` | append stats lines to `SPARSE_DELAY_STATS_FILE` |
| `SPARSE_DELAY_STATS_FILE` | `/tmp/sparse_delay_stats.log` (`sparse_delay_stats.log` on Windows) | file where stats lines are appended |
| `SPARSE_DELAY_STATS_EVERY_FRAMES` | `100` | frames between stats lines (`0` prints only on exit) |

`SPARSE_DELAY_QUARANTINE_MB` and `SPARSE_DELAY_RETAINED_MB` set how much extra
VRAM the layer may hold. Raise them if you have spare VRAM and heavy streaming;
lower them if VRAM is tight.

## Reading the stats log

Every `SPARSE_DELAY_STATS_EVERY_FRAMES` frames and at device shutdown, the layer
writes one line tagged with `pid`, `vkdevice`, and `frame`:

Memory and pool:
- `allocs`, `allocNonCacheable`, `frees`: total memory allocations, ones that
  cannot be pooled, and total frees.
- `reused`, `reusedMB`: allocations served from the pool and MB saved.
- `quarantined`, `freedEarly`, `freedEarlyMB`: sparse allocations held after
  free and how many were later freed to the driver.
- `evictBatches`, `evictMulti`, `evictMaxBatch`, `evictDeferred`: how many free
  batches ran, how many freed 2 or more blocks at once, biggest batch, and how
  many times freeing waited for a bigger batch.
- `oomRetries`: allocations saved by freeing pooled memory after an out-of-memory
  error.
- `quarantineMB`, `peakQuarantine`: current and highest held memory in MB.

Sparse binds and releases:
- `bindCalls`, `binds`, `bindsSkipped`, `bindFastPath`: total `vkQueueBindSparse`
  calls, calls sent to the driver, calls skipped completely, and calls handled
  without the main device lock.
- `filtered`, `dropped`, `bindsCoalesced`, `retainedUnbinds`: bind items
  checked, bind/unbind items dropped, neighboring incoming binds merged into
  bigger ranges, and held unbind ranges recorded.
- `releases`, `releaseTiles`, `releaseOps`, `releaseCoalesced`,
  `releaseDeferred`, `releasedMB`: release submits sent to the driver, total
  tiles unmapped, bind ops sent after merging, tiles merged
  (`releaseTiles - releaseOps`), times release waited for a bigger batch, and
  total MB unmapped.
- `releaseWaits`, `retainedCompactions`, `retainedMB`, `peakRetained`,
  `pendingReleases`: cross-queue waits, dead-entry cleanups, current and highest
  held tile memory in MB, and releases still running on the GPU.

Resources and errors:
- `resCreates`, `resDestroys`, `resurrected`, `destroyDeferred`: sparse
  image/buffer creates, destroys, cache hits, and handles saved for reuse.
- `missing`, `invalidations`: missing trackers and forced tracker resets (both
  should normally be `0`).
