// Muse Glimmer's full layers in a prefill chunk, on SM121 (GB10): 16 query heads a KV head, head_dim 128, against a paged
// FP8 (E4M3) KV cache of one token a page, each row up to its own key.
//
// A block takes 8 consecutive rows' query group of one KV head (a warp a row, its 16 heads the MMA's rows) over all their
// keys, 64 a tile. The queries and keys have unit RMS, which three things follow from. The queries round to E4M3 as the
// keys already are, so the scores run on the FP8 tensor cores, twice BF16's rate, on the cache's own bytes. No score
// passes 44, so exp2(score) fits FP32 and BF16 as it is: no running maximum, no rescaling. P V runs in BF16, V converted
// once a tile (exact). Four producer warps gather the pages with cp.async and convert V while the others compute.

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cstdint>

namespace {

constexpr int D = 128, G = 16;       // head_dim, query heads a KV head
constexpr int ROWS = 8;              // rows a block, a compute warp each
constexpr int PRODUCERS = 4;         // warps
constexpr int THREADS = (ROWS + PRODUCERS) * 32, FIRST = ROWS * 32, MOVERS = PRODUCERS * 32;
constexpr int BN = 64;               // keys a tile
constexpr int STAGES = 3;            // raw tiles: one computed (its keys), one converted (its values), one loading
constexpr int KROW = D + 16;         // 144 and 272 bytes: a fragment's eight rows fall on different banks
constexpr int VROW = 2 * D + 16;
constexpr int SMEM = STAGES * BN * (KROW + D) + 2 * BN * VROW;
constexpr float QSCALE = 32.f;       // |q| <= sqrt(D), so 32 q stays under E4M3's 448 and leaves its subnormals to 0.0005

__device__ __forceinline__ void mma_fp8(float d[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_bf16(float d[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ void ldsm_x4(uint32_t r[4], const void* smem) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}
__device__ __forceinline__ void ldsm_x4_trans(uint32_t r[4], const void* smem) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ uint32_t e4m3x2_bf16(uint32_t two) {  // exact
  const __half_raw a = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(two & 0xff), __NV_E4M3);
  const __half_raw b = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>((two >> 8) & 0xff), __NV_E4M3);
  return pack_bf16(__half2float(__half(a)), __half2float(__half(b)));
}

struct Params {
  const __nv_bfloat16* q;  // [T, heads, D]
  const uint8_t* k;        // [pages, 1, KV heads, D] E4M3
  const uint8_t* v;
  const int32_t* pages;    // the sequences' pages end to end
  const int32_t* blocks;   // [blocks, 4]: first row, its sequence's first place in `pages`, the keys that row sees, rows
  __nv_bfloat16* out;      // [T, heads, D]
  int64_t q_stride, page_stride, out_stride;
  float scale_log2;
};

__global__ void __launch_bounds__(THREADS, 1) attention_kernel(const Params p) {
  extern __shared__ __align__(16) uint8_t smem[];
  const int32_t* b = p.blocks + 4 * blockIdx.x;
  const int kvh = blockIdx.y, row0 = b[0], seen0 = b[2], rows = b[3], keys = seen0 + rows - 1;
  const int32_t* pages = p.pages + b[1];
  const int tiles = (keys + BN - 1) / BN;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  uint8_t* ks = smem;                               // [STAGES][BN][KROW]
  uint8_t* vs = ks + STAGES * BN * KROW;            // [STAGES][BN][D]
  uint8_t* vt = vs + STAGES * BN * D;               // [2][BN][VROW] BF16

  if (warp >= ROWS) {
    const int me = threadIdx.x - FIRST;
    const uint8_t* kbase = p.k + kvh * D;
    const uint8_t* vbase = p.v + kvh * D;
    constexpr int ITEMS = BN * (D / 16) / MOVERS;  // 16-byte pieces of a tile's keys (and as many of its values) a thread
    int pg[ITEMS];
    auto fetch = [&](int tile) {
#pragma unroll
      for (int n = 0; n < ITEMS; ++n) pg[n] = pages[min(tile * BN + (me + n * MOVERS) / (D / 16), keys - 1)];
    };
    auto load = [&](int tile) {
      const int stage = tile % STAGES;
#pragma unroll
      for (int n = 0; n < ITEMS; ++n) {
        const int i = me + n * MOVERS, r = i / (D / 16), at = i % (D / 16) * 16;
        cp_async16(ks + (stage * BN + r) * KROW + at, kbase + pg[n] * p.page_stride + at);
        cp_async16(vs + (stage * BN + r) * D + at, vbase + pg[n] * p.page_stride + at);
      }
    };
    auto convert = [&](int tile) {
      const uint8_t* raw = vs + (tile % STAGES) * BN * D;
      uint8_t* dst = vt + (tile & 1) * BN * VROW;
#pragma unroll 4
      for (int i = me; i < BN * D / 8; i += MOVERS) {  // 8 values a step
        const int r = i / (D / 8), at = i % (D / 8);
        const uint2 w = *reinterpret_cast<const uint2*>(raw + r * D + at * 8);
        *reinterpret_cast<uint4*>(dst + r * VROW + at * 16) =
            make_uint4(e4m3x2_bf16(w.x), e4m3x2_bf16(w.x >> 16), e4m3x2_bf16(w.y), e4m3x2_bf16(w.y >> 16));
      }
    };
    fetch(0); load(0); cp_commit();
    if (tiles > 1) { fetch(1); load(1); }
    cp_commit();
    if (tiles > 2) fetch(2);
    cp_wait<1>();
    asm volatile("bar.sync 1, %0;" :: "n"(MOVERS));
    convert(0);
    for (int it = 0; it < tiles; ++it) {
      __syncthreads();  // tile it is ready; tile it - 1's stage and buffer are free
      if (it + 2 < tiles) load(it + 2);
      cp_commit();
      if (it + 3 < tiles) fetch(it + 3);
      cp_wait<1>();
      asm volatile("bar.sync 1, %0;" :: "n"(MOVERS));
      if (it + 1 < tiles) convert(it + 1);
    }
    return;
  }

  const bool live = warp < rows;
  const int limit = seen0 + warp;  // the keys this warp's row sees
  uint32_t qa[D / 32][4];          // Q in E4M3 A fragments: rows (heads) g, g + 8; dims 32 c + 4 t.. and 16 further on
  if (live) {
    const __nv_bfloat16* src = p.q + static_cast<int64_t>(row0 + warp) * p.q_stride + static_cast<int64_t>(kvh * G + g) * D;
#pragma unroll
    for (int c = 0; c < D / 32; ++c) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const __nv_bfloat16* s = src + (e & 1) * 8 * D + 32 * c + (e >> 1) * 16 + 4 * t;
        uint32_t w = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i)
          w |= static_cast<uint32_t>(__nv_cvt_float_to_fp8(__bfloat162float(s[i]) * QSCALE, __NV_SATFINITE, __NV_E4M3)) << (8 * i);
        qa[c][e] = w;
      }
    }
  }
  float acc[D / 8][4], sum[2] = {0.f, 0.f};
#pragma unroll
  for (int i = 0; i < D / 8; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
  const float scale = p.scale_log2 / QSCALE;

  for (int it = 0; it < tiles; ++it) {
    __syncthreads();
    if (!live) continue;
    const uint8_t* kt = ks + (it % STAGES) * BN * KROW;
    const uint8_t* vb = vt + (it & 1) * BN * VROW;
    const bool partial = (it + 1) * BN > limit;
    uint32_t pa[BN / 8][2];  // P in BF16 A fragments, eight keys each
#pragma unroll
    for (int n = 0; n < BN / 8; ++n) {
      float s[4] = {0.f, 0.f, 0.f, 0.f};
      const uint8_t* at = kt + (n * 8 + (lane & 7)) * KROW + (lane >> 3) * 16;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        uint32_t r[4];
        ldsm_x4(r, at + h * 64);
        mma_fp8(s, qa[2 * h], r[0], r[1]);
        mma_fp8(s, qa[2 * h + 1], r[2], r[3]);
      }
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        s[e] = exp2f(s[e] * scale);
        if (partial && it * BN + n * 8 + 2 * t + (e & 1) >= limit) s[e] = 0.f;
        sum[e >> 1] += s[e];
      }
      pa[n][0] = pack_bf16(s[0], s[1]);
      pa[n][1] = pack_bf16(s[2], s[3]);
    }
#pragma unroll
    for (int j = 0; j < BN / 16; ++j) {
      const uint32_t a[4] = {pa[2 * j][0], pa[2 * j][1], pa[2 * j + 1][0], pa[2 * j + 1][1]};
      // matrices (keys 0-7, dims 0-7), (keys 8-15, dims 0-7), then the next eight dims
      const uint8_t* at = vb + (j * 16 + ((lane >> 3) & 1) * 8 + (lane & 7)) * VROW + (lane >> 4) * 16;
#pragma unroll
      for (int i = 0; i < D / 16; ++i) {
        uint32_t r[4];
        ldsm_x4_trans(r, at + i * 32);
        mma_bf16(acc[2 * i], a, r[0], r[1]);
        mma_bf16(acc[2 * i + 1], a, r[2], r[3]);
      }
    }
  }
  if (!live) return;
  __nv_bfloat16* dst = p.out + static_cast<int64_t>(row0 + warp) * p.out_stride + static_cast<int64_t>(kvh * G + g) * D;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    float total = sum[h];
    total += __shfl_xor_sync(0xffffffffu, total, 1);
    total += __shfl_xor_sync(0xffffffffu, total, 2);
    const float inv = 1.f / total;
#pragma unroll
    for (int i = 0; i < D / 8; ++i)
      *reinterpret_cast<uint32_t*>(dst + h * 8 * D + 8 * i + 2 * t) = pack_bf16(acc[i][2 * h] * inv, acc[i][2 * h + 1] * inv);
  }
}

}  // namespace

void attention(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor pages, torch::Tensor blocks, torch::Tensor out, double sm_scale) {
  TORCH_CHECK(q.dim() == 3 && q.size(2) == D && q.size(1) == k.size(2) * G && q.stride(2) == 1 && q.stride(1) == D, "muse_attn: queries");
  TORCH_CHECK(k.element_size() == 1 && k.size(3) == D && k.stride(0) == v.stride(0) && k.stride(2) == D, "muse_attn: an FP8 cache");
  TORCH_CHECK(pages.dtype() == torch::kInt && blocks.dtype() == torch::kInt && blocks.is_contiguous() && blocks.size(1) == 4, "muse_attn: blocks");
  static const bool sized = [] {
    C10_CUDA_CHECK(cudaFuncSetAttribute(attention_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
    return true;
  }();
  (void)sized;
  const Params p{reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()), reinterpret_cast<const uint8_t*>(k.data_ptr()),
                 reinterpret_cast<const uint8_t*>(v.data_ptr()), pages.data_ptr<int32_t>(), blocks.data_ptr<int32_t>(),
                 reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), q.stride(0), k.stride(0), out.stride(0),
                 static_cast<float>(sm_scale * 1.4426950408889634)};
  // a KV head's blocks run together: its keys and values stay in L2
  attention_kernel<<<dim3(static_cast<unsigned>(blocks.size(0)), static_cast<unsigned>(k.size(2))), THREADS, SMEM, at::cuda::getCurrentCUDAStream()>>>(p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("attention", &attention); }
