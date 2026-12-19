// Native vectorized small-M (M <= 32) MXFP8 GEMV/GEMM kernel for GB10 (SM120/SM121).
//
// Weights: [N, K] float8_e4m3fn with block-32 E8M0 uint8 scales [N, K / 32].
// Input:   [M, K] bfloat16 (M <= 32), loaded once per CTA per K-tile into shared memory.
// Output:  [M, N] bfloat16 or float32, with optional fused clamped_relu2(clamp_scale) epilogue.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <cstdint>
#include <type_traits>

namespace {

constexpr int kTileK = 512;  // 32 lanes * 16 weights/lane = 16 groups of 32 weights
constexpr int kMaxM = 32;
constexpr int kTcTileK = 256;            // 4x larger K-tile cuts __syncthreads() by 4x
constexpr int kTcSubK = 64;              // 4 mma_k16 steps per sw staging block
constexpr int kTcSmemStrideA = kTcTileK + 8;
constexpr int kTcSmemStrideW = kTcSubK + 8;

__device__ __forceinline__ float e8m0_to_f32(uint8_t e) {
  return __int_as_float(static_cast<int>(e) << 23);
}

__device__ __forceinline__ float clamped_relu2(float x, float clamp_scale, float inv_clamp_scale) {
  x = __bfloat162float(__float2bfloat16_rn(x));  // the unfused paths activate the BF16 output of w1
  const float c = clamp_scale * tanhf(x * inv_clamp_scale);
  const float cb = __bfloat162float(__float2bfloat16_rn(c));
  const float r = cb > 0.0f ? cb : 0.0f;
  return r * r;
}

template <bool kOutFp32>
__device__ __forceinline__ void store_elem(void* out, int64_t idx, float v) {
  if constexpr (kOutFp32) {
    reinterpret_cast<float*>(out)[idx] = v;
  } else {
    reinterpret_cast<__nv_bfloat16*>(out)[idx] = __float2bfloat16_rn(v);
  }
}

template <bool kActRelu2, bool kOutFp32>
__device__ __forceinline__ void store_tc_quad(
    void* out,
    int M,
    int N,
    int m0,
    int m1,
    int col0,
    int col1,
    float v0,
    float v1,
    float v2,
    float v3,
    float clamp_scale,
    float inv_clamp_scale) {
  if constexpr (kActRelu2) {
    v0 = clamped_relu2(v0, clamp_scale, inv_clamp_scale);
    v1 = clamped_relu2(v1, clamp_scale, inv_clamp_scale);
    v2 = clamped_relu2(v2, clamp_scale, inv_clamp_scale);
    v3 = clamped_relu2(v3, clamp_scale, inv_clamp_scale);
  }
  if (m0 < M) {
    if (col0 < N) store_elem<kOutFp32>(out, static_cast<int64_t>(m0) * N + col0, v0);
    if (col1 < N) store_elem<kOutFp32>(out, static_cast<int64_t>(m0) * N + col1, v1);
  }
  if (m1 < M) {
    if (col0 < N) store_elem<kOutFp32>(out, static_cast<int64_t>(m1) * N + col0, v2);
    if (col1 < N) store_elem<kOutFp32>(out, static_cast<int64_t>(m1) * N + col1, v3);
  }
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(addr));
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
        "r"(b0), "r"(b1),
        "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

// Tensor-Core small-M kernel (M <= 32, K % 64 == 0) using mma.sync.aligned.m16n8k16.
// Supports kSplitK in {1, 2, 4} where kSplitK warps cooperate on the same output row group along K,
// and overlaps DRAM weight loads with Tensor Core MMA across k_sub steps.
template <int kThreads, int kSmemStride>
__device__ __forceinline__ void mxfp8_load_x_tile(
    const __nv_bfloat16* __restrict__ x, int64_t stride_x, __nv_bfloat16* sx,
    int M, int k0, int tile_k, int tid) {
  const int vecs_x = tile_k >> 3;
  for (int idx = tid; idx < M * vecs_x; idx += kThreads) {
    const int m = idx / vecs_x, v = idx - m * vecs_x;
    *reinterpret_cast<uint4*>(sx + m * kSmemStride + (v << 3)) =
        *reinterpret_cast<const uint4*>(x + static_cast<int64_t>(m) * stride_x + k0 + (v << 3));
  }
  __syncthreads();
}

template <int kWarpNTiles>
__device__ __forceinline__ void mxfp8_prefetch_w_tile(
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws,
    int N, int64_t stride_w, int64_t stride_ws, int warp_row0, int w_r, int k_abs_c,
    uint4 (&wv)[kWarpNTiles], uint8_t (&sb)[kWarpNTiles], bool init_zero) {
#pragma unroll
  for (int nt = 0; nt < kWarpNTiles; ++nt) {
    const int row = warp_row0 + nt * 8 + w_r;
    if (row < N) {
      wv[nt] = __ldcs(reinterpret_cast<const uint4*>(w + static_cast<int64_t>(row) * stride_w + k_abs_c));
      sb[nt] = __ldcs(ws + static_cast<int64_t>(row) * stride_ws + (k_abs_c >> 5));
    } else if (init_zero) {
      wv[nt] = make_uint4(0, 0, 0, 0);
      sb[nt] = 127;
    }
  }
}

template <int kNumWarps, int kWarpNTiles, int kMTiles, int kSplitK, bool kActRelu2, bool kOutFp32>
__global__ void __launch_bounds__(kNumWarps * 32) mxfp8_small_tc_kernel(
    const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws,
    void* __restrict__ out, int M, int N, int K, int64_t stride_x, int64_t stride_w, int64_t stride_ws,
    float clamp_scale, float inv_clamp_scale) {
  static_assert(kNumWarps % kSplitK == 0 && (kSplitK == 1 || kWarpNTiles == 1));
  constexpr int kRowGroups = kNumWarps / kSplitK;

  __shared__ __align__(16) __nv_bfloat16 sx[kMTiles * 16][kTcSmemStrideA];
  __shared__ __align__(16) __nv_bfloat16 sw[kNumWarps][kWarpNTiles][8][kTcSmemStrideW];

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int row_grp = (kSplitK > 1) ? (warp / kSplitK) : warp;
  const int split_id = (kSplitK > 1) ? (warp % kSplitK) : 0;
  const int warp_row0 = (blockIdx.x * kRowGroups + row_grp) * (kWarpNTiles * 8);

  float acc[kMTiles][kWarpNTiles][4] = {};
  const int w_r = lane >> 2, w_c = (lane & 3) << 4;
  const int a_r = lane & 15, a_c_off = (lane >> 4) << 3;
  const int b_r = lane & 7, b_c_off = (lane >> 3) << 3;

  for (int k0 = 0; k0 < K; k0 += kTcTileK) {
    const int tile_k = min(kTcTileK, K - k0);
    mxfp8_load_x_tile<kNumWarps * 32, kTcSmemStrideA>(x, stride_x, &sx[0][0], M, k0, tile_k, tid);

    if (warp_row0 < N) {
      const int k_sub_start = split_id * kTcSubK, k_sub_step = kSplitK * kTcSubK;
      if (k_sub_start < tile_k) {
        uint4 wv_curr[kWarpNTiles];
        uint8_t sb_curr[kWarpNTiles];
        mxfp8_prefetch_w_tile<kWarpNTiles>(w, ws, N, stride_w, stride_ws, warp_row0, w_r, k0 + k_sub_start + w_c, wv_curr, sb_curr, true);

        for (int k_sub = k_sub_start; k_sub < tile_k; k_sub += k_sub_step) {
#pragma unroll
          for (int nt = 0; nt < kWarpNTiles; ++nt) {
            const float w_scale = e8m0_to_f32(sb_curr[nt]);
            const uint32_t w_words[4] = {wv_curr[nt].x, wv_curr[nt].y, wv_curr[nt].z, wv_curr[nt].w};
            uint32_t bf_words[8];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              const __half2_raw h_lo = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(w_words[q] & 0xFFFFu), __NV_E4M3);
              const __half2_raw h_hi = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(w_words[q] >> 16), __NV_E4M3);
              const float2 f_lo = __half22float2(*reinterpret_cast<const __half2*>(&h_lo));
              const float2 f_hi = __half22float2(*reinterpret_cast<const __half2*>(&h_hi));
              const __nv_bfloat162 b_lo = __float22bfloat162_rn(make_float2(f_lo.x * w_scale, f_lo.y * w_scale));
              const __nv_bfloat162 b_hi = __float22bfloat162_rn(make_float2(f_hi.x * w_scale, f_hi.y * w_scale));
              bf_words[2 * q] = *reinterpret_cast<const uint32_t*>(&b_lo);
              bf_words[2 * q + 1] = *reinterpret_cast<const uint32_t*>(&b_hi);
            }
            *reinterpret_cast<uint4*>(sw[warp][nt][w_r] + w_c) = make_uint4(bf_words[0], bf_words[1], bf_words[2], bf_words[3]);
            *reinterpret_cast<uint4*>(sw[warp][nt][w_r] + w_c + 8) = make_uint4(bf_words[4], bf_words[5], bf_words[6], bf_words[7]);
          }
          __syncwarp();

          const int k_sub_next = k_sub + k_sub_step;
          if (k_sub_next < tile_k) {
            mxfp8_prefetch_w_tile<kWarpNTiles>(w, ws, N, stride_w, stride_ws, warp_row0, w_r, k0 + k_sub_next + w_c, wv_curr, sb_curr, false);
          }

#pragma unroll
          for (int nt = 0; nt < kWarpNTiles; ++nt) {
            uint32_t b00, b01, b10, b11, b20, b21, b30, b31;
            ldmatrix_x4(b00, b01, b10, b11, sw[warp][nt][b_r] + b_c_off);
            ldmatrix_x4(b20, b21, b30, b31, sw[warp][nt][b_r] + 32 + b_c_off);
#pragma unroll
            for (int mt = 0; mt < kMTiles; ++mt) {
              uint32_t a0, a1, a2, a3;
              ldmatrix_x4(a0, a1, a2, a3, sx[mt * 16 + a_r] + k_sub + a_c_off);
              mma_m16n8k16_bf16(acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3], a0, a1, a2, a3, b00, b01, acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3]);
              ldmatrix_x4(a0, a1, a2, a3, sx[mt * 16 + a_r] + k_sub + 16 + a_c_off);
              mma_m16n8k16_bf16(acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3], a0, a1, a2, a3, b10, b11, acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3]);
              ldmatrix_x4(a0, a1, a2, a3, sx[mt * 16 + a_r] + k_sub + 32 + a_c_off);
              mma_m16n8k16_bf16(acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3], a0, a1, a2, a3, b20, b21, acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3]);
              ldmatrix_x4(a0, a1, a2, a3, sx[mt * 16 + a_r] + k_sub + 48 + a_c_off);
              mma_m16n8k16_bf16(acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3], a0, a1, a2, a3, b30, b31, acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3]);
            }
          }
          __syncwarp();
        }
      }
    }
    __syncthreads();
  }

  const int group_id = lane >> 2, n_off0 = (lane & 3) * 2, n_off1 = n_off0 + 1;

  if constexpr (kSplitK > 1) {
    float* red = reinterpret_cast<float*>(&sx[0][0]);
    const int stride_m = kMTiles * 16 * 8, grp_base = (row_grp * kSplitK + split_id) * stride_m;
    if (warp_row0 < N) {
#pragma unroll
      for (int mt = 0; mt < kMTiles; ++mt) {
        const int m0 = mt * 16 + group_id, m1 = m0 + 8;
        red[grp_base + m0 * 8 + n_off0] = acc[mt][0][0]; red[grp_base + m0 * 8 + n_off1] = acc[mt][0][1];
        red[grp_base + m1 * 8 + n_off0] = acc[mt][0][2]; red[grp_base + m1 * 8 + n_off1] = acc[mt][0][3];
      }
    }
    __syncthreads();
    if (warp_row0 >= N) return;
    if (split_id == 0) {
      const int r_base = row_grp * kSplitK * stride_m;
#pragma unroll
      for (int mt = 0; mt < kMTiles; ++mt) {
        const int m0 = mt * 16 + group_id, m1 = m0 + 8;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
#pragma unroll
        for (int s = 0; s < kSplitK; ++s) {
          v0 += red[r_base + s * stride_m + m0 * 8 + n_off0]; v1 += red[r_base + s * stride_m + m0 * 8 + n_off1];
          v2 += red[r_base + s * stride_m + m1 * 8 + n_off0]; v3 += red[r_base + s * stride_m + m1 * 8 + n_off1];
        }
        store_tc_quad<kActRelu2, kOutFp32>(out, M, N, m0, m1, warp_row0 + n_off0, warp_row0 + n_off1, v0, v1, v2, v3, clamp_scale, inv_clamp_scale);
      }
    }
    return;
  }

  if (warp_row0 >= N) return;

#pragma unroll
  for (int mt = 0; mt < kMTiles; ++mt) {
    const int m0 = mt * 16 + group_id, m1 = m0 + 8;
#pragma unroll
    for (int nt = 0; nt < kWarpNTiles; ++nt) {
      store_tc_quad<kActRelu2, kOutFp32>(
          out, M, N, m0, m1, warp_row0 + nt * 8 + n_off0, warp_row0 + nt * 8 + n_off1,
          acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3], clamp_scale, inv_clamp_scale);
    }
  }
}

template <int kNumWarps, int kWarpNTiles, int kMTiles, int kSplitK = 1>
void dispatch_tc(
    const __nv_bfloat16* x, const uint8_t* w, const uint8_t* ws, void* out,
    int M, int N, int K, int64_t sx, int64_t sw, int64_t sws,
    bool act_relu2, float cs, bool out_fp32, cudaStream_t stream) {
  constexpr int rows_per_block = (kNumWarps / kSplitK) * kWarpNTiles * 8;
  const int blocks = (N + rows_per_block - 1) / rows_per_block;
  const float inv_cs = 1.0f / cs;
  auto launch = [&](auto act, auto fp32) {
    mxfp8_small_tc_kernel<kNumWarps, kWarpNTiles, kMTiles, kSplitK, decltype(act)::value, decltype(fp32)::value>
        <<<blocks, kNumWarps * 32, 0, stream>>>(x, w, ws, out, M, N, K, sx, sw, sws, cs, inv_cs);
  };
  if (act_relu2) { out_fp32 ? launch(std::true_type{}, std::true_type{}) : launch(std::true_type{}, std::false_type{}); }
  else { out_fp32 ? launch(std::false_type{}, std::true_type{}) : launch(std::false_type{}, std::false_type{}); }
}

template <int kNumWarps, int kRows, int kM, bool kActRelu2, bool kOutFp32>
__global__ void __launch_bounds__(kNumWarps * 32) mxfp8_small_m_kernel(
    const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws,
    void* __restrict__ out, int M, int N, int K, int64_t stride_x, int64_t stride_w, int64_t stride_ws,
    float clamp_scale, float inv_clamp_scale) {
  extern __shared__ __align__(16) __nv_bfloat16 sx[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int row0 = (blockIdx.x * kNumWarps + warp) * kRows;

  float acc[kRows][kM] = {};
  const bool row_valid = row0 < N;

  for (int k0 = 0; k0 < K; k0 += kTileK) {
    const int tile_k = min(kTileK, K - k0);
    mxfp8_load_x_tile<kNumWarps * 32, kTileK>(x, stride_x, sx, M, k0, tile_k, tid);

    const int lane_k = lane << 4;
    if (row_valid && lane_k < tile_k) {
      const int g = (k0 + lane_k) >> 5, k_global = k0 + lane_k;
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
        const int row = row0 + r;
        if (row >= N) break;
        const uint4 wv = __ldcs(reinterpret_cast<const uint4*>(w + static_cast<int64_t>(row) * stride_w + k_global));
        const float w_scale = e8m0_to_f32(__ldcs(ws + static_cast<int64_t>(row) * stride_ws + g));
        const uint16_t* w2 = reinterpret_cast<const uint16_t*>(&wv);
        float w_f[16];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const __half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2(w2[i], __NV_E4M3);
          const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
          w_f[2 * i] = f2.x; w_f[2 * i + 1] = f2.y;
        }
#pragma unroll
        for (int m = 0; m < kM; ++m) {
          if (m >= M) break;
          const uint4* xp = reinterpret_cast<const uint4*>(sx + m * kTileK + lane_k);
          const uint4 xv0 = xp[0], xv1 = xp[1];
          const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
          const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
          float dot = 0.0f;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const float2 xf0 = __bfloat1622float2(xb0[j]), xf1 = __bfloat1622float2(xb1[j]);
            dot = fmaf(w_f[2 * j], xf0.x, dot); dot = fmaf(w_f[2 * j + 1], xf0.y, dot);
            dot = fmaf(w_f[8 + 2 * j], xf1.x, dot); dot = fmaf(w_f[8 + 2 * j + 1], xf1.y, dot);
          }
          acc[r][m] = fmaf(dot, w_scale, acc[r][m]);
        }
      }
    }
    __syncthreads();
  }
  if (!row_valid) return;
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    const int row = row0 + r;
    if (row >= N) break;
#pragma unroll
    for (int m = 0; m < kM; ++m) {
      if (m >= M) break;
      float v = acc[r][m];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
      if (lane == 0) {
        if constexpr (kActRelu2) v = clamped_relu2(v, clamp_scale, inv_clamp_scale);
        store_elem<kOutFp32>(out, static_cast<int64_t>(m) * N + row, v);
      }
    }
  }
}

template <int kNumWarps, int kRows>
void dispatch_m(
    const __nv_bfloat16* x, const uint8_t* w, const uint8_t* ws, void* out,
    int M, int N, int K, int64_t sx, int64_t sw, int64_t sws,
    bool act_relu2, float cs, bool out_fp32, cudaStream_t stream) {
  const int blocks = (N + kNumWarps * kRows - 1) / (kNumWarps * kRows);
  const size_t smem_bytes = static_cast<size_t>(M) * kTileK * sizeof(__nv_bfloat16);
  const float inv_cs = 1.0f / cs;
  auto go = [&](auto km) {
    constexpr int kM = decltype(km)::value;
    auto launch = [&](auto act, auto fp32) {
      mxfp8_small_m_kernel<kNumWarps, kRows, kM, decltype(act)::value, decltype(fp32)::value>
          <<<blocks, kNumWarps * 32, smem_bytes, stream>>>(x, w, ws, out, M, N, K, sx, sw, sws, cs, inv_cs);
    };
    if (act_relu2) { out_fp32 ? launch(std::true_type{}, std::true_type{}) : launch(std::true_type{}, std::false_type{}); }
    else { out_fp32 ? launch(std::false_type{}, std::true_type{}) : launch(std::false_type{}, std::false_type{}); }
  };
  if (M == 1) go(std::integral_constant<int, 1>{});
  else if (M <= 4) go(std::integral_constant<int, 4>{});
  else if (M <= 6) go(std::integral_constant<int, 6>{});
  else if (M <= 8) go(std::integral_constant<int, 8>{});
  else if (M <= 12) go(std::integral_constant<int, 12>{});
  else if (M <= 16) go(std::integral_constant<int, 16>{});
  else if (M <= 24) go(std::integral_constant<int, 24>{});
  else go(std::integral_constant<int, 32>{});
}

}  // namespace

torch::Tensor mxfp8_small_m(
    torch::Tensor x, torch::Tensor w, torch::Tensor ws, bool act_relu2, double clamp_scale, bool out_fp32) {
  const c10::cuda::CUDAGuard guard(x.device());
  TORCH_CHECK(x.is_cuda() && w.is_cuda() && ws.is_cuda());
  TORCH_CHECK(x.dtype() == torch::kBFloat16 && w.dtype() == torch::kFloat8_e4m3fn && ws.dtype() == torch::kUInt8);
  TORCH_CHECK(x.dim() == 2 && w.dim() == 2 && ws.dim() == 2 && x.stride(1) == 1 && w.stride(1) == 1 && ws.stride(1) == 1);
  const int M = static_cast<int>(x.size(0)), K = static_cast<int>(x.size(1)), N = static_cast<int>(w.size(0));
  TORCH_CHECK(w.size(1) == K && ws.size(0) == N && ws.size(1) == K / 32 && K % 32 == 0 && M >= 0 && M <= kMaxM);
  auto out = torch::empty({M, N}, x.options().dtype(out_fp32 ? torch::kFloat32 : torch::kBFloat16));
  if (M == 0 || N == 0) return out;

  TORCH_CHECK((reinterpret_cast<uintptr_t>(x.data_ptr()) & 15) == 0 && (x.stride(0) & 7) == 0);
  TORCH_CHECK((reinterpret_cast<uintptr_t>(w.data_ptr()) & 15) == 0 && (w.stride(0) & 15) == 0);

  const auto* x_ptr = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  const auto* w_ptr = reinterpret_cast<const uint8_t*>(w.data_ptr());
  const auto* ws_ptr = ws.data_ptr<uint8_t>();
  void* out_ptr = out.data_ptr();
  const int64_t sx = x.stride(0), sw = w.stride(0), sws = ws.stride(0);
  const float cs = static_cast<float>(clamp_scale);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();

  if (M >= 9 && (K & 63) == 0) {
    if (M <= 16) {
      if (N <= 1536)      dispatch_tc<4, 1, 1, 4>(x_ptr, w_ptr, ws_ptr, out_ptr, M, N, K, sx, sw, sws, act_relu2, cs, out_fp32, stream);
      else if (N < 16384) dispatch_tc<4, 1, 1, 2>(x_ptr, w_ptr, ws_ptr, out_ptr, M, N, K, sx, sw, sws, act_relu2, cs, out_fp32, stream);
      else                dispatch_tc<8, 2, 1, 1>(x_ptr, w_ptr, ws_ptr, out_ptr, M, N, K, sx, sw, sws, act_relu2, cs, out_fp32, stream);
    } else {
      if (N <= 1536)      dispatch_tc<4, 1, 2, 4>(x_ptr, w_ptr, ws_ptr, out_ptr, M, N, K, sx, sw, sws, act_relu2, cs, out_fp32, stream);
      else if (N < 16384) dispatch_tc<4, 1, 2, 2>(x_ptr, w_ptr, ws_ptr, out_ptr, M, N, K, sx, sw, sws, act_relu2, cs, out_fp32, stream);
      else                dispatch_tc<8, 2, 2, 1>(x_ptr, w_ptr, ws_ptr, out_ptr, M, N, K, sx, sw, sws, act_relu2, cs, out_fp32, stream);
    }
  } else if (N <= 1536) {
    dispatch_m<4, 1>(x_ptr, w_ptr, ws_ptr, out_ptr, M, N, K, sx, sw, sws, act_relu2, cs, out_fp32, stream);
  } else if (N >= 8192 && M <= 16) {
    dispatch_m<8, 2>(x_ptr, w_ptr, ws_ptr, out_ptr, M, N, K, sx, sw, sws, act_relu2, cs, out_fp32, stream);
  } else {
    dispatch_m<8, 1>(x_ptr, w_ptr, ws_ptr, out_ptr, M, N, K, sx, sw, sws, act_relu2, cs, out_fp32, stream);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("mxfp8_small_m", &mxfp8_small_m, "Small-M MXFP8 GEMV/GEMM with optional clamped_relu2");
}
