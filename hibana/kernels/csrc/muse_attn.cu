// Muse Glimmer's full layers in a prefill chunk, on SM121 (GB10): 16 query heads a KV head, head_dim 128, against a paged
// FP8 (E4M3) KV cache of one token a page, each row up to its own key.
//
// A block takes 8 consecutive rows' query group of one KV head (a warp a row, its 16 heads the MMA's rows) over all their
// keys, 64 a tile. The queries and keys have unit RMS, which three things follow from. The queries round to E4M3 as the
// keys already are, so the scores run on the FP8 tensor cores, twice BF16's rate, on the cache's own bytes. No score
// passes 44, so exp2(score) and its sums fit FP32. P V runs on the FP8 tensor cores too: P rounds to E4M3 under a power of
// two of its row's and tile's own, so a long flat tail keeps its mass, and the rounded weights are what is summed to one.
// Four producer warps gather the pages with cp.async and turn V's tiles to columns while the others compute.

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
constexpr int TURN = 4;               // products between two into the same registers: the second waits for the first
constexpr int KROW = D + 16;         // 144 and 80 bytes: a fragment's eight rows fall on different banks
constexpr int VROW = BN + 16;
constexpr int SMEM = STAGES * (BN * (KROW + D) + D * VROW);
constexpr float QSCALE = 32.f;       // |q| <= sqrt(D), so 32 q stays under E4M3's 448 and leaves its subnormals to 0.0005

__device__ __forceinline__ void mma_fp8(float d[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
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
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ uint32_t pack_e4m3(float a, float b, float c, float d) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(b), "f"(a));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(d), "f"(c));
  return lo | static_cast<uint32_t>(hi) << 16;
}
// where a tile's values wait: sixteen-byte pieces turned so that the eight keys a warp reads together lie on different banks
__device__ __forceinline__ int raw_at(int r, int piece) { return r * D + ((piece + (r >> 4 & 1) * 4 + (r >> 1 & 3)) & 7) * 16; }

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
  // [STAGES][D][VROW] the values by column. Byte 32 j + 16 h + 4 t + i is key 8 (4 j + 2 h + i / 2) + 2 t + i % 2: the four
  // whose scores one thread holds after the Q K product
  uint8_t* vt = vs + STAGES * BN * D;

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
        cp_async16(vs + stage * BN * D + raw_at(r, i % (D / 16)), vbase + pg[n] * p.page_stride + at);
      }
    };
    auto convert = [&](int tile) {
      const uint8_t* raw = vs + (tile % STAGES) * BN * D;
      uint8_t* dst = vt + (tile % STAGES) * D * VROW;
#pragma unroll
      for (int i = me; i < BN * D / 16; i += MOVERS) {  // four keys' four values a step
        const int part = i & 7, dim = (i >> 3 & 31) * 4, j = i >> 8;
        const int key = 32 * j + 16 * (part >> 2) + 2 * (part & 3);
        uint32_t w[4];
#pragma unroll
        for (int n = 0; n < 4; ++n) w[n] = *reinterpret_cast<const uint32_t*>(raw + raw_at(key + 8 * (n >> 1) + (n & 1), dim >> 4) + (dim & 15));
        const uint32_t a = __byte_perm(w[0], w[1], 0x5140), b = __byte_perm(w[2], w[3], 0x5140);
        const uint32_t c = __byte_perm(w[0], w[1], 0x7362), d = __byte_perm(w[2], w[3], 0x7362);
        const uint32_t out[4] = {__byte_perm(a, b, 0x5410), __byte_perm(a, b, 0x7632), __byte_perm(c, d, 0x5410), __byte_perm(c, d, 0x7632)};
#pragma unroll
        for (int n = 0; n < 4; ++n) *reinterpret_cast<uint32_t*>(dst + (dim + n) * VROW + 32 * j + 4 * part) = out[n];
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
      __syncthreads();  // tile it is ready; tile it - 1's keys and tile it - 2's columns are free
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
  float unit[2] = {0.f, 0.f}, top[2] = {-1e30f, -1e30f};  // log2 of what one means in acc and sum; the highest so far

  uint32_t a[BN / 32][4];  // P's A fragments, 32 keys each
  auto weigh = [&](int it) {
    const uint8_t* kt = ks + (it % STAGES) * BN * KROW;
    const bool partial = (it + 1) * BN > limit;
    float s[BN / 8][4], most[2] = {-1e30f, -1e30f};
#pragma unroll
    for (int n = 0; n < BN / 8; ++n) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.f;
#pragma unroll
    for (int part = 0; part < BN / 8 * 2; part += TURN) {
      const int h = part / (BN / 8), n = part % (BN / 8);
      uint32_t r[TURN][4];
#pragma unroll
      for (int u = 0; u < TURN; ++u) ldsm_x4(r[u], kt + ((n + u) * 8 + (lane & 7)) * KROW + (lane >> 3) * 16 + h * 64);
#pragma unroll
      for (int u = 0; u < TURN; ++u) mma_fp8(s[n + u], qa[2 * h], r[u][0], r[u][1]);
#pragma unroll
      for (int u = 0; u < TURN; ++u) mma_fp8(s[n + u], qa[2 * h + 1], r[u][2], r[u][3]);
    }
#pragma unroll
    for (int n = 0; n < BN / 8; ++n) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        s[n][e] *= scale;
        if (partial && it * BN + n * 8 + 2 * t + (e & 1) >= limit) s[n][e] = -1e30f;
        most[e >> 1] = fmaxf(most[e >> 1], s[n][e]);
      }
    }
    float shift[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      most[h] = fmaxf(most[h], __shfl_xor_sync(0xffffffffu, most[h], 1));
      most[h] = fmaxf(most[h], __shfl_xor_sync(0xffffffffu, most[h], 2));
      top[h] = fmaxf(top[h], most[h]);
      // the tile's highest weight in (2^7, 2^8]; a tile 2^40 under the highest so far rounds to nothing
      const float next = ceilf(fmaxf(most[h], top[h] - 40.f)) - 8.f, turn = exp2f(unit[h] - next);
      unit[h] = next, shift[h] = -next, sum[h] *= turn;
#pragma unroll
      for (int i = 0; i < D / 8; ++i) acc[i][2 * h] *= turn, acc[i][2 * h + 1] *= turn;
    }
#pragma unroll
    for (int n = 0; n < BN / 8; ++n)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        // to E4M3's four significant bits, so the sum is of the weights the product takes
        s[n][e] = __uint_as_float((__float_as_uint(exp2f(s[n][e] + shift[e >> 1])) + 0x80000u) & 0xfff00000u);
        sum[e >> 1] += s[n][e];
      }
#pragma unroll
    for (int j = 0; j < BN / 32; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int n = 4 * j + (e >> 1) * 2, h = (e & 1) * 2;
        a[j][e] = pack_e4m3(s[n][h], s[n][h + 1], s[n + 1][h], s[n + 1][h + 1]);
      }
  };
  auto add = [&](int it) {
    const uint8_t* vb = vt + (it % STAGES) * D * VROW;
#pragma unroll
    for (int i = 0; i < D / 8; i += TURN) {
      uint32_t r[TURN][4];
#pragma unroll
      for (int u = 0; u < TURN; ++u) ldsm_x4(r[u], vb + ((i + u) * 8 + (lane & 7)) * VROW + (lane >> 3) * 16);
#pragma unroll
      for (int u = 0; u < TURN; ++u) mma_fp8(acc[i + u], a[0], r[u][0], r[u][1]);
#pragma unroll
      for (int u = 0; u < TURN; ++u) mma_fp8(acc[i + u], a[1], r[u][2], r[u][3]);
    }
  };
  // Two compute warps share a tensor core. One runs half a tile behind, so that core works while either takes its exponentials.
  const bool behind = warp >= ROWS / 2;
  for (int it = 0; it < tiles; ++it) {
    __syncthreads();
    if (!live) continue;
    if (behind && it) add(it - 1);
    weigh(it);
    if (!behind) add(it);
  }
  if (live && behind) add(tiles - 1);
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
