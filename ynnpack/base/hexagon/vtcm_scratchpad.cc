// Copyright 2026 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "ynnpack/base/hexagon/vtcm_scratchpad.h"

#include <cstddef>
#include <iterator>
#include <mutex>

#include "slinky/base/util.h"

#if defined(__hexagon__)
#include "HAP_compute_res.h"
#endif

namespace ynn {
namespace hexagon {
namespace {

// Allocations are rounded up to whole VTCM alignment units, so every block
// starts at an aligned address.
constexpr size_t kVtcmAlignment = 128;

// How long to wait for VTCM to become available, in microseconds.
constexpr unsigned int kAcquireTimeoutUs = 10000;

size_t round_up(size_t size) {
  return (size + kVtcmAlignment - 1) & ~(kVtcmAlignment - 1);
}

}  // namespace

vtcm_scratchpad::vtcm_scratchpad(size_t size) {
#if defined(__hexagon__)
  // Request no more than is currently available, since other clients may hold
  // some of VTCM.
  unsigned int total_size = 0;
  unsigned int avail_size = 0;
  compute_res_vtcm_page_t total_layout;
  compute_res_vtcm_page_t avail_layout;
  if (HAP_compute_res_query_VTCM(0, &total_size, &total_layout, &avail_size,
                                 &avail_layout) == 0) {
    size = size < avail_size ? size : avail_size;
  } else {
    size = 0;
  }
  size &= ~(kVtcmAlignment - 1);

  compute_res_attr_t attr;
  if (size > 0 && HAP_compute_res_attr_init(&attr) == 0 &&
      HAP_compute_res_attr_set_vtcm_param(&attr, size,
                                          /*b_single_page=*/0) == 0) {
    context_id_ = HAP_compute_res_acquire(&attr, kAcquireTimeoutUs);
    if (context_id_ != 0) {
      base_ = static_cast<char*>(HAP_compute_res_attr_get_vtcm_ptr(&attr));
    }
  }
  if (base_ == nullptr && context_id_ != 0) {
    HAP_compute_res_release(context_id_);
    context_id_ = 0;
  }
#else
  (void)size;
#endif
  if (base_ != nullptr) {
    capacity_ = size;
    free_blocks_.emplace(0, size);
  }
}

vtcm_scratchpad::~vtcm_scratchpad() {
#if defined(__hexagon__)
  if (context_id_ != 0) {
    HAP_compute_res_release(context_id_);
  }
#endif
}

bool vtcm_scratchpad::in_vtcm(const void* ptr) const {
  const char* p = static_cast<const char*>(ptr);
  return base_ != nullptr && p >= base_ && p < base_ + capacity_;
}

void* vtcm_scratchpad::allocate(size_t size, size_t alignment) {
  if (base_ != nullptr && alignment <= kVtcmAlignment) {
    const size_t needed = round_up(size == 0 ? 1 : size);
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto it = free_blocks_.begin(); it != free_blocks_.end(); ++it) {
      if (it->second < needed) continue;
      const size_t offset = it->first;
      const size_t remaining = it->second - needed;
      free_blocks_.erase(it);
      if (remaining > 0) {
        free_blocks_.emplace(offset + needed, remaining);
      }
      ++vtcm_allocations_;
      return base_ + offset;
    }
  }
  {
    std::lock_guard<std::mutex> lock(mutex_);
    ++heap_fallbacks_;
  }
  return slinky::allocate_bytes(size, alignment);
}

void vtcm_scratchpad::free(void* ptr, size_t size) {
  if (!in_vtcm(ptr)) {
    slinky::deallocate_bytes(ptr);
    return;
  }

  std::lock_guard<std::mutex> lock(mutex_);
  size_t offset = static_cast<char*>(ptr) - base_;
  size_t block = round_up(size == 0 ? 1 : size);

  // Coalesce with the following free block, then the preceding one.
  auto next = free_blocks_.lower_bound(offset);
  if (next != free_blocks_.end() && offset + block == next->first) {
    block += next->second;
    next = free_blocks_.erase(next);
  }
  if (next != free_blocks_.begin()) {
    auto prev = std::prev(next);
    if (prev->first + prev->second == offset) {
      prev->second += block;
      return;
    }
  }
  free_blocks_.emplace(offset, block);
}

}  // namespace hexagon
}  // namespace ynn
