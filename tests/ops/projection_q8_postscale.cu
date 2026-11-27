// Experimental fused FP16 integer GEMM. A 32-wide K group is accumulated in FP32 before multiplying
// by its row-specific FP16 scale. No partial matrices go to global memory.
#include "ops/projection_q8_postscale.h"
#include "core/device.h"
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <mma.h>
#include <limits>
#include <stdexcept>

namespace ninfer::test {
namespace wm = nvcuda::wmma;

namespace {
constexpr int kRows = 32, kCols = 64, kStride = 40, kThreads = 256;

// Normalize each BF16 input column as in the production tensor-core path.
__global__ void stage_input(const __nv_bfloat16* x, __half* x16, float* inverse, int k) {
    __shared__ float maxima[kThreads];
    const auto offset = static_cast<std::size_t>(blockIdx.x) * k;
    float maximum = 0.0F;
    for (int i = threadIdx.x; i < k; i += kThreads) {
        maximum = fmaxf(maximum, fabsf(__bfloat162float(x[offset + i])));
    }
    maxima[threadIdx.x] = maximum;
    __syncthreads();
    for (int stride = kThreads / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            maxima[threadIdx.x] = fmaxf(maxima[threadIdx.x], maxima[threadIdx.x + stride]);
        }
        __syncthreads();
    }
    int exponent = 0;
    if (maxima[0] > 0 && isfinite(maxima[0])) {
        int power;
        frexpf(maxima[0], &power);
        exponent = 15 - power;
    }
    for (int i = threadIdx.x; i < k; i += kThreads) {
        x16[offset + i] = __float2half_rn(ldexpf(__bfloat162float(x[offset + i]), exponent));
    }
    if (threadIdx.x == 0) { inverse[blockIdx.x] = ldexpf(1.0F, -exponent); }
}

// Each warp computes a 16x16 partial with two K=16 MMAs. Store its opaque accumulator
// fragment in shared memory so the CUDA code can identify each output row on any supported
// architecture. Apply that row's group scale before accumulating the next group.
__global__ void __launch_bounds__(kThreads)
    grouped_projection(const int8_t* __restrict__ codes, const __half* __restrict__ scales,
                       const __half* __restrict__ x, const float* __restrict__ inv, float* out,
                       int k, int n, int cols, int ldc) {
    __shared__ __align__(32) __half a[kRows][kStride], b[kCols][kStride];
    __shared__ __align__(32) float partials[kThreads / 32][256];
    __shared__ float row_scales[kRows];
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32, warp_row = warp / (kCols / 16) * 16,
        warp_col  = warp % (kCols / 16) * 16;
    int first_row = blockIdx.x * kRows, first_col = blockIdx.y * kCols;
    float y[8] = {};
    for (int at = 0; at < k; at += 32) {
        for (int i = threadIdx.x; i < kRows * 32; i += kThreads) {
            int r = i / 32, j = i % 32;
            a[r][j] = __float2half_rn(
                first_row + r < n ? float(codes[size_t(first_row + r) * k + at + j]) : 0.f);
        }
        for (int i = threadIdx.x; i < kCols * 32; i += kThreads) {
            int c = i / 32, j = i % 32;
            b[c][j] =
                first_col + c < cols ? x[size_t(first_col + c) * k + at + j] : __float2half_rn(0);
        }
        if (threadIdx.x < kRows)
            row_scales[threadIdx.x] =
                first_row + threadIdx.x < n
                    ? __half2float(scales[(size_t(first_row + threadIdx.x) * k + at) / 32])
                    : 0.f;
        __syncthreads();
        wm::fragment<wm::accumulator, 16, 16, 16, float> part;
        wm::fill_fragment(part, 0.f);
#pragma unroll
        for (int j = 0; j < 32; j += 16) {
            wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> av;
            wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> bv;
            wm::load_matrix_sync(av, &a[warp_row][j], kStride);
            wm::load_matrix_sync(bv, &b[warp_col][j], kStride);
            wm::mma_sync(part, av, bv, part);
        }
        wm::store_matrix_sync(partials[warp], part, 16, wm::mem_row_major);
        __syncwarp();
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            int v = l * 32 + lane;
            y[l]  = fmaf(partials[warp][v], row_scales[warp_row + v / 16], y[l]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int l = 0; l < 8; ++l) {
        int v = l * 32 + lane, r = first_row + warp_row + v / 16, c = first_col + warp_col + v % 16;
        if (r < n && c < cols) out[size_t(c) * ldc + r] = y[l] * inv[c];
    }
}
} // namespace

void projection_q8_postscale(const Tensor& x, std::span<const ops::Q8Weight> weights, Tensor& out,
                             DeviceArena& workspace, cudaStream_t stream) {
    const int k = x.ne[0], cols = x.ne[1];
    if (!x.data || x.dtype != DType::BF16 || !x.is_contiguous() || x.ne[2] != 1 || x.ne[3] != 1 ||
        k <= 0 || k % 32 || cols <= 0 || cols > 65535 * kCols) {
        throw std::invalid_argument("invalid input for Q8 postscale experiment");
    }
    int total = 0;
    for (const auto& w : weights) {
        if (!w.values || !w.scales || w.k != k || w.rows <= 0 ||
            w.rows > std::numeric_limits<int>::max() - total) {
            throw std::invalid_argument("invalid matrix for Q8 postscale experiment");
        }
        total += w.rows;
    }
    if (!total || !out.data || out.dtype != DType::FP32 || !out.is_contiguous() ||
        out.ne[0] != total || out.ne[1] != cols || out.ne[2] != 1 || out.ne[3] != 1) {
        throw std::invalid_argument("invalid output for Q8 postscale experiment");
    }
    const auto scope = workspace.scope();
    auto* x16 =
        static_cast<__half*>(workspace.alloc_bytes(static_cast<std::size_t>(k) * cols * 2).data);
    auto* inv = static_cast<float*>(
        workspace.alloc_bytes(static_cast<std::size_t>(cols) * sizeof(float)).data);
    stage_input<<<cols, kThreads, 0, stream>>>(static_cast<const __nv_bfloat16*>(x.data), x16, inv,
                                               k);
    CUDA_CHECK(cudaGetLastError());
    int first = 0;
    for (const auto& w : weights) {
        const dim3 grid((w.rows - 1) / kRows + 1, (cols - 1) / kCols + 1);
        grouped_projection<<<grid, kThreads, 0, stream>>>(
            w.values, static_cast<const __half*>(w.scales), x16, inv,
            static_cast<float*>(out.data) + first, k, w.rows, cols, total);
        CUDA_CHECK(cudaGetLastError());
        first += w.rows;
    }
}
} // namespace ninfer::test
