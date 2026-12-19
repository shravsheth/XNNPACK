// Copyright 2026 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <benchmark/benchmark.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "slinky/base/util.h"
#include "ynnpack/base/hexagon/vtcm_scratchpad.h"
#include "ynnpack/base/type.h"
#include "ynnpack/include/ynnpack.h"
#include "ynnpack/subgraph/runtime.h"

namespace ynn {
namespace {

using subgraph_ptr =
    std::unique_ptr<ynn_subgraph, decltype(&ynn_delete_subgraph)>;
using runtime_ptr = std::unique_ptr<ynn_runtime, decltype(&ynn_delete_runtime)>;

subgraph_ptr create_subgraph(size_t num_external_values, uint32_t flags = 0) {
  ynn_subgraph_t subgraph = nullptr;
  ynn_create_subgraph(num_external_values, flags, &subgraph);
  return subgraph_ptr(subgraph, &ynn_delete_subgraph);
}

runtime_ptr create_runtime(ynn_subgraph_t subgraph, uint32_t flags) {
  ynn_runtime_t runtime = nullptr;
  ynn_create_runtime(subgraph, nullptr, flags, &runtime);
  return runtime_ptr(runtime, &ynn_delete_runtime);
}

constexpr int kNumInputs = 9;
constexpr int kNumAdds = kNumInputs - 1;
// Each internal intermediate is an add output that is consumed by the next add.
constexpr int kNumIntermediates = kNumAdds - 1;

// Size of the VTCM region requested on Hexagon. Kaanapali (v81) has 8 MB.
constexpr size_t kVtcmBytes = 8 * 1024 * 1024;

struct allocation_stats {
  int64_t count = 0;
  int64_t bytes = 0;
};

// Chain of adds: out = (((x0 + x1) + x2) + ... + x8). Every add writes a value
// that is consumed by exactly one other node, so each of the 7 intermediates is
// an internal buffer that the scheduler is free to fuse away.
void BM_ElementwiseChain(benchmark::State& state) {
  const size_t rows = state.range(0);
  const size_t cols = state.range(1);
  const bool scheduled = state.range(2) != 0;
  const bool scratchpad = state.range(3) != 0;
  const bool in_place = state.range(4) != 0;
  const bool vtcm = state.range(5) != 0;
  const size_t dims[2] = {rows, cols};
  const size_t num_elements = rows * cols;

  if (vtcm && !scratchpad) {
    state.SkipWithError("VTCM cases use scratchpad allocation");
    return;
  }
  std::unique_ptr<hexagon::vtcm_scratchpad> vtcm_storage;
  if (vtcm) {
    vtcm_storage = std::make_unique<hexagon::vtcm_scratchpad>(kVtcmBytes);
    if (!vtcm_storage->available()) {
      state.SkipWithError("VTCM is not available on this target");
      return;
    }
  }

  subgraph_ptr subgraph = create_subgraph(kNumInputs + 1);
  std::vector<uint32_t> input_ids(kNumInputs, YNN_INVALID_VALUE_ID);
  for (int i = 0; i < kNumInputs; ++i) {
    if (ynn_define_tensor(subgraph.get(), type_of<float>(), 2, dims, nullptr,
                          YNN_VALUE_FLAG_EXTERNAL_INPUT,
                          &input_ids[i]) != ynn_status_success) {
      state.SkipWithError("Failed to define input tensor");
      return;
    }
  }
  uint32_t out_id = YNN_INVALID_VALUE_ID;
  if (ynn_define_tensor(subgraph.get(), type_of<float>(), 2, dims, nullptr,
                        YNN_VALUE_FLAG_EXTERNAL_OUTPUT,
                        &out_id) != ynn_status_success) {
    state.SkipWithError("Failed to define output tensor");
    return;
  }

  uint32_t acc = input_ids[0];
  for (int i = 1; i < kNumInputs; ++i) {
    uint32_t next = i == kNumInputs - 1 ? out_id : YNN_INVALID_VALUE_ID;
    if (ynn_define_binary(subgraph.get(), ynn_binary_add, acc, input_ids[i],
                          &next, /*flags=*/0) != ynn_status_success) {
      state.SkipWithError("Failed to define add node");
      return;
    }
    acc = next;
  }

  if (ynn_optimize_subgraph(subgraph.get(), nullptr, /*flags=*/0) !=
      ynn_status_success) {
    state.SkipWithError("Failed to optimize subgraph");
    return;
  }

  uint32_t runtime_flags = scheduled ? 0 : YNN_RUNTIME_FLAG_NO_SCHEDULE;
  if (scratchpad) {
    runtime_flags |= YNN_RUNTIME_FLAG_SCRATCHPAD_INTERMEDIATES;
  }
  if (!in_place) {
    runtime_flags |= YNN_RUNTIME_FLAG_NO_IN_PLACE;
  }
  runtime_ptr runtime = create_runtime(subgraph.get(), runtime_flags);
  if (!runtime) {
    state.SkipWithError("Failed to create runtime");
    return;
  }

  allocation_stats stats;
  auto count_allocation = [&stats](std::size_t size, std::size_t alignment) {
    ++stats.count;
    stats.bytes += size;
    return slinky::allocate_bytes(size, alignment);
  };
  runtime->eval_config.allocate = count_allocation;
  if (vtcm) {
    hexagon::vtcm_scratchpad* storage = vtcm_storage.get();
    runtime->eval_config.allocate_scratchpad =
        [&stats, storage](std::size_t size, std::size_t alignment) {
          ++stats.count;
          stats.bytes += size;
          return storage->allocate(size, alignment);
        };
    runtime->eval_config.free_scratchpad =
        [storage](void* ptr, std::size_t size) { storage->free(ptr, size); };
  } else {
    runtime->eval_config.allocate_scratchpad = count_allocation;
  }

  if (ynn_reshape_runtime(runtime.get()) != ynn_status_success) {
    state.SkipWithError("Failed to reshape runtime");
    return;
  }

  std::vector<std::vector<float>> input_data(kNumInputs);
  for (int i = 0; i < kNumInputs; ++i) {
    input_data[i].assign(num_elements, static_cast<float>(i));
  }
  std::vector<float> out_data(num_elements, 0.0f);

  for (int i = 0; i < kNumInputs; ++i) {
    if (ynn_set_external_value_data(runtime.get(), input_ids[i],
                                    input_data[i].data()) !=
        ynn_status_success) {
      state.SkipWithError("Failed to set input data");
      return;
    }
  }
  if (ynn_set_external_value_data(runtime.get(), out_id, out_data.data()) !=
      ynn_status_success) {
    state.SkipWithError("Failed to set output data");
    return;
  }

  // Warm up so output pages are materialized, and so the stats below only
  // count the timed invocations.
  if (ynn_invoke_runtime(runtime.get()) != ynn_status_success) {
    state.SkipWithError("Failed to invoke runtime");
    return;
  }
  stats = allocation_stats();
  const size_t vtcm_allocs_before_timing =
      vtcm_storage ? vtcm_storage->vtcm_allocations() : 0;
  const size_t heap_fallbacks_before_timing =
      vtcm_storage ? vtcm_storage->heap_fallbacks() : 0;

  for (auto _ : state) {
    if (ynn_invoke_runtime(runtime.get()) != ynn_status_success) {
      state.SkipWithError("Failed to invoke runtime");
      return;
    }
  }

  const float expected =
      0.0f + 1.0f + 2.0f + 3.0f + 4.0f + 5.0f + 6.0f + 7.0f + 8.0f;
  for (size_t i = 0; i < num_elements; ++i) {
    if (out_data[i] != expected) {
      state.SkipWithError("Incorrect result");
      return;
    }
  }

  state.SetItemsProcessed(state.iterations() * num_elements * kNumAdds);
  state.counters["intermediates"] = kNumIntermediates;
  state.counters["allocs_per_invoke"] =
      benchmark::Counter(stats.count, benchmark::Counter::kAvgIterations);
  state.counters["alloc_bytes_per_invoke"] =
      benchmark::Counter(stats.bytes, benchmark::Counter::kAvgIterations);
  if (vtcm) {
    state.counters["vtcm_allocs_per_invoke"] = benchmark::Counter(
        static_cast<double>(vtcm_storage->vtcm_allocations() -
                            vtcm_allocs_before_timing),
        benchmark::Counter::kAvgIterations);
    state.counters["heap_fallbacks_per_invoke"] =
        benchmark::Counter(static_cast<double>(vtcm_storage->heap_fallbacks() -
                                               heap_fallbacks_before_timing),
                           benchmark::Counter::kAvgIterations);
  }
  state.counters["full_intermediate_bytes"] =
      kNumIntermediates * num_elements * sizeof(float);
}

void ElementwiseChainArgs(benchmark::Benchmark* b) {
  b->ArgNames({"rows", "cols", "scheduled", "scratchpad", "in_place", "vtcm"});
  const int64_t shapes[][2] = {{1, 16384}, {256, 256}, {1024, 1024}};
  for (const auto& shape : shapes) {
    for (int scheduled : {0, 1}) {
      for (int in_place : {0, 1}) {
        // Pool-backed allocation, scratchpad heap allocation, and VTCM.
        b->Args({shape[0], shape[1], scheduled, 0, in_place, 0});
        b->Args({shape[0], shape[1], scheduled, 1, in_place, 0});
        b->Args({shape[0], shape[1], scheduled, 1, in_place, 1});
      }
    }
  }
}

BENCHMARK(BM_ElementwiseChain)->Apply(ElementwiseChainArgs);

}  // namespace
}  // namespace ynn

BENCHMARK_MAIN();
