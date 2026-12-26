// Weight-only NVFP4 GEMM for SM120/SM121 at decode and verify rows: y [M, N] = gain * x [M, K] BF16 @ W^T, W in the layout of
// FlashInfer's CuTe DSL kernel (`prepare_bf16_fp4_weights`: codes [K / 16, 2 N] int32, block scales [K / 16, N] S0E5M3), which
// keeps the prefill sizes. The products and their order are that kernel's, and so are the bits but for activations under
// 2^-14, which it rounds to FP16 subnormals and this one keeps. What differs is when the weights are asked for: before the
// wait for the producer of x, and by blocks the hardware schedules.
// The same kernel reads E4M3 weights (FP8), in the order its fragments take them (`kernels/fp4.py` pack_fp8), with an FP32
// scale per output column in the place of the gain.
#include <cuda_bf16.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>

#include <algorithm>
#include <cstdint>

namespace {

constexpr int kChunk = 64;                    // K a stage holds
constexpr int kRows = 16;                     // activation rows of an mma, a row tile
constexpr int kColumns = 64;                  // output columns of one tile of FlashInfer's packing: two warps
template <bool FP8> constexpr int kWeightUnits = FP8 ? 4 * 64 : 4 * 32 + 4 * 4;  // 16-byte units of a tile's chunk: four rows of codes, then of scales

__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(valid ? 16 : 0));
}
// weights are read once per launch: evict them from L2 first
__device__ __forceinline__ void cp_async16_stream(uint32_t dst, const void* src) {
  asm volatile("{\n .reg .b64 p;\n createpolicy.fractional.L2::evict_first.b64 p, 1.0;\n"
               " cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, p;\n}\n" :: "r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }
__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}
__device__ __forceinline__ uint32_t lds8(uint32_t addr) {
  uint32_t v;
  asm volatile("ld.shared.u8 %0, [%1];\n" : "=r"(v) : "r"(addr));
  return v;
}

// d += A (16 x 16) . B (16 x 8), BF16: a code times its block scale has six significant bits, so B is exact
__device__ __forceinline__ void mma_bf16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Four E2M1 codes (the low 16 bits of u) times their scale, as two BF16 pairs. The scale S0E5M3 has FP16's bias.
__device__ __forceinline__ void decode(uint32_t u, uint32_t scale2, uint32_t& lo, uint32_t& hi) {
  // magnitudes 0, .5, 1, 1.5, 2, 3, 4, 6 in BF16: 0000 3F00 3F80 3FC0 4000 4040 4080 40C0
  const uint32_t code = u & 0x7777u;
  const uint32_t high = prmt(0x3F3F3F00u, 0x40404040u, code), low = prmt(0xC0800000u, 0xC0804000u, code);
  const uint32_t sign = (prmt(0x80808080u, 0x80808080u, u) << 1) & 0x80808080u;  // a set code bit 3 fills the byte with ones
  const uint32_t top = high | sign;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(lo) : "r"(prmt(low, top, 0x5140u)), "r"(scale2));
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(hi) : "r"(prmt(low, top, 0x7362u)), "r"(scale2));
}
// S0E5M3 (FP16's exponent bias, 15) as a BF16 pair: the byte moves to BF16's mantissa and the bias grows by 112. Every
// E4M3 scale but zero is a normal number in it
__device__ __forceinline__ uint32_t scale_pair(uint32_t s) { return s ? ((s << 4) + (112u << 7)) * 0x00010001u : 0u; }

// Two E4M3 weights (bytes 0 and 1 of w, or 2 and 3) as a BF16 pair: exponent and mantissa in place read as the value over
// 2^120, which the product restores, subnormals included
__device__ __forceinline__ uint32_t e4m3_pair(uint32_t w, uint32_t sel) {
  const uint32_t u = prmt(w, 0u, sel);
  uint32_t v;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(v) : "r"((u & 0x80008000u) | ((u & 0x7F007F00u) >> 4)), "r"(0x7B807B80u));
  return v;
}

template <int MT, int WM, int WN, bool FP8> __host__ __device__ constexpr int stage_bytes() { return WM * MT * kRows * kChunk * 2 + WN * kWeightUnits<FP8> * 16; }

// A block is WM x 2 WN warps: warp (wm, wn) owns the MT row tiles from wm MT and 32 of the output columns of tile wn / 2
// (columns 8 (wn % 2) + 16 i .. + 7); it decodes a weight fragment once for its row tiles. STAGES chunks of 64 k are in
// flight, x's rows as 16-byte units swizzled for ldmatrix. Calls of more rows take several blocks per tile, adjacent so the
// later ones find the weights in L2. Every tiling gives the same bits; splitting K does not.
template <int MT, int WM, int WN, int STAGES, bool FP8>
__global__ void __launch_bounds__(WM * WN * 64, 1) fp4_gemm_kernel(
    __nv_bfloat16* __restrict__ y, float* __restrict__ ws, int* __restrict__ counters, const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales, const float* __restrict__ gain,
    const int M_all, const int N, const int K, const int chunks_per_split) {
  constexpr int BM = WM * MT * kRows, kThreads = WM * WN * 64;
  constexpr int kABytes = BM * kChunk * 2, kStage = stage_bytes<MT, WM, WN, FP8>(), kUnits = kWeightUnits<FP8>;
  extern __shared__ __align__(128) uint8_t smem[];
  const uint32_t sbase = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  const int warp = threadIdx.x >> 5, wm = warp / (2 * WN), wn = warp % (2 * WN), lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int tiles = (M_all + BM - 1) / BM, row0 = (blockIdx.x % tiles) * BM, tile0 = blockIdx.x / tiles * WN;
  const int M = min(BM, M_all - row0);
  const int c_begin = blockIdx.y * chunks_per_split, c_end = min(c_begin + chunks_per_split, K / kChunk);
  const uint8_t* xb = reinterpret_cast<const uint8_t*>(x + static_cast<size_t>(row0) * K);
  y += static_cast<size_t>(row0) * N;

  auto load_w = [&](int c, int stage) {
    const uint32_t st = sbase + stage * kStage + kABytes;
    for (int u = threadIdx.x; u < WN * kUnits; u += kThreads) {
      const int b = tile0 + u / kUnits, i = u % kUnits;
      cp_async16_stream(st + u * 16, FP8 ? codes + static_cast<size_t>(c * 4 + (i >> 6)) * N * 16 + b * 1024 + (i & 63) * 16
                                     : i < 128 ? codes + static_cast<size_t>(c * 4 + (i >> 5)) * N * 8 + b * 512 + (i & 31) * 16
                                             : scales + static_cast<size_t>(c * 4 + ((i - 128) >> 2)) * N + b * 64 + (i & 3) * 16);
    }
  };
  auto load_a = [&](int c, int stage) {
    const uint32_t st = sbase + stage * kStage;
    for (int u = threadIdx.x; u < BM * 8; u += kThreads) {
      const int r = u >> 3, k16 = u & 7;
      const bool ok = r < M;  // rows past the call read zeros
      cp_async16(st + r * 128 + ((k16 ^ (r & 7)) << 4), xb + (static_cast<size_t>(ok ? r : 0) * K + c * kChunk) * 2 + k16 * 16, ok);
    }
  };

  float acc[MT][4][4];
#pragma unroll
  for (int i = 0; i < MT * 16; ++i) acc[i >> 4][(i >> 2) & 3][i & 3] = 0.f;

  // programmatic dependent launch: the first chunks' weights are in flight before the wait for the producer of x
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s)
    if (c_begin + s < c_end) load_w(c_begin + s, s);
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;");
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (c_begin + s < c_end) load_a(c_begin + s, s);
    cp_commit();
  }
  const uint32_t a_row = (wm * MT * kRows + (lane & 7) + ((lane >> 3) & 1) * 8) * 128;
  const int a_half = lane >> 4;
  const uint32_t code_at = (wn >> 1) * kUnits * 16 + ((wn & 1) * 32 + lane) * (FP8 ? 16 : 8);
  const uint32_t scale_at = (wn >> 1) * kUnits * 16 + 2048 + (wn & 1) * 8 + g;

  for (int c = c_begin; c < c_end; ++c) {
    const int it = c - c_begin, stage = it % STAGES;
    cp_wait<STAGES - 2>();
    __syncthreads();
    if (c + STAGES - 1 < c_end) {
      const int next = (it + STAGES - 1) % STAGES;
      load_a(c + STAGES - 1, next);
      load_w(c + STAGES - 1, next);
    }
    cp_commit();
    const uint32_t st = sbase + stage * kStage, wbase = st + kABytes;
#pragma unroll
    for (int C = 0; C < 4; ++C) {
      uint32_t b[4][2];
      if constexpr (FP8) {
        uint32_t w[4];
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(w[0]), "=r"(w[1]), "=r"(w[2]), "=r"(w[3]) : "r"(wbase + code_at + C * 1024));
#pragma unroll
        for (int nn = 0; nn < 4; ++nn) b[nn][0] = e4m3_pair(w[nn], 0x1404u), b[nn][1] = e4m3_pair(w[nn], 0x3424u);
      } else {
        uint32_t w0, w1;
        asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\n" : "=r"(w0), "=r"(w1) : "r"(wbase + code_at + C * 512));
#pragma unroll
        for (int nn = 0; nn < 4; ++nn) {
          const uint32_t w = nn < 2 ? w0 : w1;
          decode(nn & 1 ? w >> 16 : w, scale_pair(lds8(wbase + scale_at + C * 64 + nn * 16)), b[nn][0], b[nn][1]);
        }
      }
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        uint32_t a[4];
        ldmatrix_x4(a, st + a_row + mt * kRows * 128 + (((2 * C + a_half) ^ (lane & 7)) << 4));
#pragma unroll
        for (int nn = 0; nn < 4; ++nn) mma_bf16(acc[mt][nn], a, b[nn][0], b[nn][1]);
      }
    }
  }
  cp_wait<0>();

  const int col0 = (tile0 + (wn >> 1)) * kColumns + (wn & 1) * 8 + 2 * t;
  const bool split = gridDim.y > 1;
#pragma unroll
  for (int i = 0; i < 2 * MT; ++i) {
    const int mt = i >> 1, half = i & 1, m = (wm * MT + mt) * kRows + g + half * 8;
    if (m < M) {
#pragma unroll
      for (int nn = 0; nn < 4; ++nn) {
        const float v0 = acc[mt][nn][2 * half], v1 = acc[mt][nn][2 * half + 1];
        const int n = col0 + nn * 16;
        const size_t at = static_cast<size_t>(m) * N + n;
        if (split) *reinterpret_cast<float2*>(ws + static_cast<size_t>(blockIdx.y * M_all + row0) * N + at) = make_float2(v0, v1);
        else *reinterpret_cast<__nv_bfloat162*>(y + at) = __floats2bfloat162_rn(v0 * gain[FP8 ? n : 0], v1 * gain[FP8 ? n + 1 : 0]);
      }
    }
  }
  if (!split) return;
  // the last split of this (row tile, columns) sums the partials in split order
  __shared__ int last;
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) last = atomicAdd(counters + blockIdx.x, 1) == static_cast<int>(gridDim.y) - 1;
  __syncthreads();
  if (!last) return;
  __threadfence();
  constexpr int BN = WN * kColumns;
  for (int idx = threadIdx.x; idx < M * (BN / 2); idx += kThreads) {
    const int n = tile0 * kColumns + (idx % (BN / 2)) * 2;
    const size_t at = static_cast<size_t>(idx / (BN / 2)) * N + n;
    float2 sum = make_float2(0.f, 0.f);
    for (int sp = 0; sp < static_cast<int>(gridDim.y); ++sp) {
      const float2 v = __ldcg(reinterpret_cast<const float2*>(ws + static_cast<size_t>(sp * M_all + row0) * N + at));
      sum.x += v.x;
      sum.y += v.y;
    }
    *reinterpret_cast<__nv_bfloat162*>(y + at) = __floats2bfloat162_rn(sum.x * gain[FP8 ? n : 0], sum.y * gain[FP8 ? n + 1 : 0]);
  }
  if (threadIdx.x == 0) counters[blockIdx.x] = 0;
}

template <int MT, int WM, int WN, int STAGES, bool FP8>
void launch(torch::Tensor y, torch::Tensor ws, torch::Tensor counters, torch::Tensor x, torch::Tensor codes, torch::Tensor scales,
            torch::Tensor gain, int M, int N, int K, int splits) {
  constexpr int BM = WM * MT * kRows, smem = STAGES * stage_bytes<MT, WM, WN, FP8>();
  static_assert(smem <= 101376, "more shared memory than an SM120 block may use");
  TORCH_CHECK(N % (WN * kColumns) == 0, "N must be a multiple of the block's columns");
  const int tiles = (M + BM - 1) / BM, columns = N / (WN * kColumns);
  TORCH_CHECK(splits == 1 || (ws.numel() >= static_cast<int64_t>(splits) * M * N && counters.numel() >= columns * tiles), "workspace too small");
  auto kernel = fp4_gemm_kernel<MT, WM, WN, STAGES, FP8>;
  static const bool sized = [&] {  // once per instantiation, before any graph capture
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    return true;
  }();
  (void)sized;
  // programmatic stream serialization: the kernel may start while its producer runs, and waits for it before reading x
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(columns * tiles, splits);
  config.blockDim = dim3(WM * WN * 64);
  config.dynamicSmemBytes = smem;
  config.stream = c10::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  config.attrs = attr;
  config.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&config, kernel, reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), static_cast<float*>(ws.data_ptr()),
      static_cast<int*>(counters.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), static_cast<const uint8_t*>(codes.data_ptr()),
      static_cast<const uint8_t*>(scales.data_ptr()), static_cast<const float*>(gain.data_ptr()), M, N, K, (K / kChunk + splits - 1) / splits));
}

}  // namespace

void check(const torch::Tensor& x, const torch::Tensor& y, int M, int N, int K) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == at::kBFloat16 && x.is_contiguous() && x.dim() == 2 && M >= 1 && K % kChunk == 0,
              "x must be a contiguous bf16 CUDA matrix, K a multiple of 64");
  TORCH_CHECK(y.is_cuda() && y.dtype() == at::kBFloat16 && y.is_contiguous() && y.dim() == 2 && y.size(0) == M && y.size(1) == N,
              "y must be a contiguous bf16 [M, N]");
}

// `config` = MT * 1000 + WM * 100 + WN * 10 + STAGES (kernels/fp4.py TILINGS)
#define TILING(MT, WM, WN, ST, FP8) if (config == MT * 1000 + WM * 100 + WN * 10 + ST) return launch<MT, WM, WN, ST, FP8>

void fp4_gemm(torch::Tensor x, torch::Tensor codes, torch::Tensor scales, torch::Tensor gain, torch::Tensor y, int64_t config, int64_t splits,
              torch::Tensor ws, torch::Tensor counters) {
  const int M = x.size(0), K = x.size(1), N = scales.size(1);
  check(x, y, M, N, K);
  TORCH_CHECK(codes.dtype() == at::kInt && scales.dtype() == at::kByte && gain.dtype() == at::kFloat && codes.is_contiguous() && scales.is_contiguous()
              && scales.size(0) == K / 16 && codes.size(0) == K / 16 && codes.size(1) == 2 * N, "weight layout mismatch");
  TORCH_CHECK(splits >= 1 && splits <= K / kChunk, "more splits than chunks");
#define FP4(MT, WM, WN, ST) TILING(MT, WM, WN, ST, false)(y, ws, counters, x, codes, scales, gain, M, N, K, static_cast<int>(splits));
  FP4(1, 1, 2, 6) FP4(1, 2, 1, 4) FP4(2, 1, 4, 4) FP4(3, 1, 4, 4) FP4(4, 1, 4, 4) FP4(2, 2, 2, 4) FP4(2, 2, 4, 4) FP4(4, 1, 8, 3) FP4(2, 2, 8, 3)
  TORCH_CHECK(false, "unknown tiling ", config);
}

// y [M, N] = scale [N] * x [M, K] BF16 @ W^T, W E4M3 [K / 16, 16 N] in the kernel's order; ws [splits, M, N], counters zero
void fp8_gemm(torch::Tensor x, torch::Tensor codes, torch::Tensor scale, torch::Tensor y, int64_t config, int64_t splits, torch::Tensor ws,
              torch::Tensor counters) {
  const int M = x.size(0), K = x.size(1), N = scale.numel();
  check(x, y, M, N, K);
  TORCH_CHECK(codes.dtype() == at::kByte && scale.dtype() == at::kFloat && codes.is_contiguous() && codes.numel() == static_cast<int64_t>(N) * K, "weight layout mismatch");
  TORCH_CHECK(splits >= 1 && splits <= K / kChunk && ws.dtype() == at::kFloat && counters.dtype() == at::kInt, "more splits than chunks");
#define E4M3(MT, WM, WN, ST) TILING(MT, WM, WN, ST, true)(y, ws, counters, x, codes, codes, scale, M, N, K, static_cast<int>(splits));
  E4M3(1, 1, 1, 6) E4M3(1, 1, 1, 4)
  TORCH_CHECK(false, "unknown tiling ", config);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fp4_gemm", &fp4_gemm, "weight-only NVFP4 GEMM at decode rows (SM120/121)");
  m.def("fp8_gemm", &fp8_gemm, "weight-only E4M3 GEMM at decode rows (SM120/121)");
}
