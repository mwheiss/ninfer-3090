#pragma once

#include "core/arena.h"
#include "ninfer/ops/projection_fp32.h"

namespace ninfer::test {

// Benchmark control for projection_tc_fp32. Stage the integer codes exactly and apply
// the row-specific scale after each 32-value FP32 partial dot. Linked into tests only.
void projection_q8_postscale(const Tensor& x, std::span<const ops::Q8Weight> weights, Tensor& out,
                             DeviceArena& workspace, cudaStream_t stream);

} // namespace ninfer::test
