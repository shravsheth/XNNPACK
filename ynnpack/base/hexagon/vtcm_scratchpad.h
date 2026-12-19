// Copyright 2026 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#ifndef XNNPACK_YNNPACK_BASE_HEXAGON_VTCM_SCRATCHPAD_H_
#define XNNPACK_YNNPACK_BASE_HEXAGON_VTCM_SCRATCHPAD_H_

#include <cstddef>
#include <map>
#include <mutex>

namespace ynn {
namespace hexagon {

// Serves scratchpad allocations from a VTCM region acquired from the Hexagon
// compute resource manager. Requests that don't fit in the region, or that
// need stricter alignment than VTCM provides, are served from the heap.
//
// On targets without VTCM (including host builds), `available()` is false and
// every allocation is served from the heap.
class vtcm_scratchpad {
 public:
  explicit vtcm_scratchpad(size_t size);
  ~vtcm_scratchpad();

  vtcm_scratchpad(const vtcm_scratchpad&) = delete;
  vtcm_scratchpad& operator=(const vtcm_scratchpad&) = delete;

  bool available() const { return base_ != nullptr; }
  size_t capacity() const { return capacity_; }

  // Allocation and free follow the `slinky::eval_config` `allocate` and `free`
  // contracts. `free` must be passed the size the block was allocated with.
  void* allocate(size_t size, size_t alignment);
  void free(void* ptr, size_t size);

  size_t vtcm_allocations() const { return vtcm_allocations_; }
  size_t heap_fallbacks() const { return heap_fallbacks_; }

 private:
  bool in_vtcm(const void* ptr) const;

  unsigned int context_id_ = 0;
  char* base_ = nullptr;
  size_t capacity_ = 0;

  std::mutex mutex_;
  // Free VTCM blocks, keyed by offset from `base_`, with their sizes.
  std::map<size_t, size_t> free_blocks_;
  size_t vtcm_allocations_ = 0;
  size_t heap_fallbacks_ = 0;
};

}  // namespace hexagon
}  // namespace ynn

#endif  // XNNPACK_YNNPACK_BASE_HEXAGON_VTCM_SCRATCHPAD_H_
