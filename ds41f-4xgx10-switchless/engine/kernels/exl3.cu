// EXL3 (ExLlamaV3 mul1 trellis) decode GEMV, routed MoE, weight reconstruction,
// and sm_110a tcgen05 FP16 prefill GEMM kernels.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "common/check.h"
#include "kernels/common.cuh"
#include "kernels/dsk.h"
#include "kernels/exl3.cuh"

namespace dsk {
namespace {

using exl3::dq8_mul1;
using exl3::had128_warp;
using exl3::mma_f16;

// =============================================================================================
// 1. 128-point Walsh-Hadamard transform kernels (pre-scale suh or post-scale svh)

// bf16 x [M, K] (row stride ld_x) * fp16 suh [K] -> H_128 -> fp16 xh [M, K]
// 256 threads/CTA (8 warps = 8 blocks of 128 cols per CTA) for full DRAM BW saturation on Thor.
__global__ void __launch_bounds__(256) k_had128_bf16_to_f16(const __nv_bfloat16* __restrict__ x,
                                                            const __half* __restrict__ suh,
                                                            __half* __restrict__ xh, int M, int K, int ld_x) {
  const int row = blockIdx.y;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int blk = blockIdx.x * 8 + warp;
  if (row >= M || blk * 128 >= K) return;
  const size_t xoff = (size_t)row * ld_x + (size_t)blk * 128 + lane * 4;
  const size_t ooff = (size_t)row * K + (size_t)blk * 128 + lane * 4;
  const uint2 xv = __ldg(reinterpret_cast<const uint2*>(x + xoff));
  const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&xv.x);
  const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&xv.y);
  float v0 = __bfloat162float(__low2bfloat16(b0));
  float v1 = __bfloat162float(__high2bfloat16(b0));
  float v2 = __bfloat162float(__low2bfloat16(b1));
  float v3 = __bfloat162float(__high2bfloat16(b1));
  if (suh) {
    const uint2 sv = __ldg(reinterpret_cast<const uint2*>(suh + (size_t)blk * 128 + lane * 4));
    const __half2 s0 = *reinterpret_cast<const __half2*>(&sv.x);
    const __half2 s1 = *reinterpret_cast<const __half2*>(&sv.y);
    v0 *= __half2float(__low2half(s0));
    v1 *= __half2float(__high2half(s0));
    v2 *= __half2float(__low2half(s1));
    v3 *= __half2float(__high2half(s1));
  }
  had128_warp(v0, v1, v2, v3, lane);
  pdl_launch_dependents();
  __half2 o0 = __floats2half2_rn(v0, v1);
  __half2 o1 = __floats2half2_rn(v2, v3);
  uint2 out;
  out.x = *reinterpret_cast<uint32_t*>(&o0);
  out.y = *reinterpret_cast<uint32_t*>(&o1);
  *reinterpret_cast<uint2*>(xh + ooff) = out;
}

struct Exl3GroupArgs {
  const __nv_bfloat16* x[4];
  const uint16_t* trellis[4];
  const __half* suh[4];
  const __half* svh[4];
  float* yf[4];
  __nv_bfloat16* yb[4];
};

// Grouped 128-pt Hadamard for G <= 4 independent inputs in one launch -> contiguous xh[G][M][K]
__global__ void __launch_bounds__(256) k_had128_grouped(Exl3GroupArgs args, __half* __restrict__ xh,
                                                        int G, int M, int K, int ld_x) {
  const int gr = blockIdx.y;
  const int g = gr / M;
  const int row = gr - g * M;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int blk = blockIdx.x * 8 + warp;
  if (g >= G || blk * 128 >= K) return;
  const size_t xoff = (size_t)row * ld_x + (size_t)blk * 128 + lane * 4;
  const size_t ooff = ((size_t)g * M + row) * K + (size_t)blk * 128 + lane * 4;
  const uint2 xv = __ldg(reinterpret_cast<const uint2*>(args.x[g] + xoff));
  const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&xv.x);
  const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&xv.y);
  float v0 = __bfloat162float(__low2bfloat16(b0));
  float v1 = __bfloat162float(__high2bfloat16(b0));
  float v2 = __bfloat162float(__low2bfloat16(b1));
  float v3 = __bfloat162float(__high2bfloat16(b1));
  const __half* suh = args.suh[g];
  if (suh) {
    const uint2 sv = __ldg(reinterpret_cast<const uint2*>(suh + (size_t)blk * 128 + lane * 4));
    const __half2 s0 = *reinterpret_cast<const __half2*>(&sv.x);
    const __half2 s1 = *reinterpret_cast<const __half2*>(&sv.y);
    v0 *= __half2float(__low2half(s0));
    v1 *= __half2float(__high2half(s0));
    v2 *= __half2float(__low2half(s1));
    v3 *= __half2float(__high2half(s1));
  }
  had128_warp(v0, v1, v2, v3, lane);
  pdl_launch_dependents();
  __half2 o0 = __floats2half2_rn(v0, v1);
  __half2 o1 = __floats2half2_rn(v2, v3);
  *reinterpret_cast<uint2*>(xh + ooff) = make_uint2(*reinterpret_cast<uint32_t*>(&o0), *reinterpret_cast<uint32_t*>(&o1));
}

// Pair Hadamard: reads shared bf16 x [M, K] ONCE, writes xh1 = H128(x * suh1) and xh3 = H128(x * suh3)
__global__ void __launch_bounds__(256) k_had128_pair(const __nv_bfloat16* __restrict__ x,
                                                     const __half* __restrict__ suh1,
                                                     const __half* __restrict__ suh3,
                                                     __half* __restrict__ xh1,
                                                     __half* __restrict__ xh3, int M, int K) {
  const int row = blockIdx.y;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int blk = blockIdx.x * 8 + warp;
  if (row >= M || blk * 128 >= K) return;
  const size_t off = (size_t)row * K + (size_t)blk * 128 + lane * 4;
  const size_t soff = (size_t)blk * 128 + lane * 4;
  const uint2 xv = __ldg(reinterpret_cast<const uint2*>(x + off));
  const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&xv.x);
  const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&xv.y);
  const float x0 = __bfloat162float(__low2bfloat16(b0)), x1 = __bfloat162float(__high2bfloat16(b0));
  const float x2 = __bfloat162float(__low2bfloat16(b1)), x3 = __bfloat162float(__high2bfloat16(b1));
  const uint2 s1v = __ldg(reinterpret_cast<const uint2*>(suh1 + soff));
  const uint2 s3v = __ldg(reinterpret_cast<const uint2*>(suh3 + soff));
  const __half2 a0 = *reinterpret_cast<const __half2*>(&s1v.x), a1 = *reinterpret_cast<const __half2*>(&s1v.y);
  const __half2 c0 = *reinterpret_cast<const __half2*>(&s3v.x), c1 = *reinterpret_cast<const __half2*>(&s3v.y);
  float u0 = x0 * __half2float(__low2half(a0)), u1 = x1 * __half2float(__high2half(a0));
  float u2 = x2 * __half2float(__low2half(a1)), u3 = x3 * __half2float(__high2half(a1));
  float v0 = x0 * __half2float(__low2half(c0)), v1 = x1 * __half2float(__high2half(c0));
  float v2 = x2 * __half2float(__low2half(c1)), v3 = x3 * __half2float(__high2half(c1));
  had128_warp(u0, u1, u2, u3, lane);
  had128_warp(v0, v1, v2, v3, lane);
  pdl_launch_dependents();
  __half2 ho0 = __floats2half2_rn(u0, u1), ho1 = __floats2half2_rn(u2, u3);
  *reinterpret_cast<uint2*>(xh1 + off) = make_uint2(*reinterpret_cast<uint32_t*>(&ho0), *reinterpret_cast<uint32_t*>(&ho1));
  ho0 = __floats2half2_rn(v0, v1); ho1 = __floats2half2_rn(v2, v3);
  *reinterpret_cast<uint2*>(xh3 + off) = make_uint2(*reinterpret_cast<uint32_t*>(&ho0), *reinterpret_cast<uint32_t*>(&ho1));
}

#ifndef DSGB10_SM110
// fp32 y_h [M, N] -> H_128 * fp16 svh [N] -> bf16 yb and/or fp32 yf (row stride ld_y)
__global__ void k_had128_f32_out(const float* __restrict__ yh, const __half* __restrict__ svh,
                                 float* __restrict__ yf, __nv_bfloat16* __restrict__ yb, int M, int N, int ld_y) {
  const int row = blockIdx.y;
  const int blk = blockIdx.x;
  const int lane = threadIdx.x;
  if (row >= M) return;
  const size_t ioff = (size_t)row * N + (size_t)blk * 128 + lane * 4;
  const size_t ooff = (size_t)row * ld_y + (size_t)blk * 128 + lane * 4;
  const float4 fv = *reinterpret_cast<const float4*>(yh + ioff);
  float v0 = fv.x, v1 = fv.y, v2 = fv.z, v3 = fv.w;
  had128_warp(v0, v1, v2, v3, lane);
  if (svh) {
    const uint2 sv = *reinterpret_cast<const uint2*>(svh + (size_t)blk * 128 + lane * 4);
    const __half2 s0 = *reinterpret_cast<const __half2*>(&sv.x);
    const __half2 s1 = *reinterpret_cast<const __half2*>(&sv.y);
    v0 *= __half2float(__low2half(s0));
    v1 *= __half2float(__high2half(s0));
    v2 *= __half2float(__low2half(s1));
    v3 *= __half2float(__high2half(s1));
  }
  if (yf) *reinterpret_cast<float4*>(yf + ooff) = make_float4(v0, v1, v2, v3);
  if (yb) {
    uint2 out;
    out.x = pack_bf16x2(v0, v1);
    out.y = pack_bf16x2(v2, v3);
    *reinterpret_cast<uint2*>(yb + ooff) = out;
  }
}
#endif

// =============================================================================================
// 2. EXL3 Trellis Reconstruction: [K/16, N/16, 16*BPW] -> fp16 [K, N] (KN) or [N, K] (NK)
// Each CTA (256 threads = 8 warps) reconstructs 16 K-rows x 128 N-cols (8 contiguous 16x16 tiles).
template <int BPW, bool TRANSPOSE_NK>
__global__ void __launch_bounds__(256) k_exl3_reconstruct(const uint16_t* __restrict__ trellis,
                                                          __half* __restrict__ out,
                                                          int K, int N, int n_block_off, int n_blocks_total) {
  constexpr int kK2 = exl3_k2(BPW);
  constexpr int kPackedU16 = 8 * kK2;
  constexpr int kPackedU32 = 4 * kK2;
  constexpr int kTileBytes = 8 * kPackedU16 * 2;  // 8 contiguous tiles
  constexpr int kNumInt4 = kTileBytes / 16;       // 8 * kK2

  __shared__ uint32_t s_packed[8][kPackedU32];
  __shared__ __half2 s_tile[16][8][8];  // [k_in_16][n16_tile][pair_in_16]

  const int t = threadIdx.x;
  const int lane = t & 31;
  const int warp = t >> 5;
  const int kb = blockIdx.y;
  const int nb8 = blockIdx.x;  // in [0, N/128)
  const int n_blocks_out = N >> 4;

  const uint16_t* src = trellis + ((size_t)kb * n_blocks_total + (size_t)n_block_off + (size_t)nb8 * 8) * kPackedU16;
  const int4* src4 = reinterpret_cast<const int4*>(src);
  int4* dst4 = reinterpret_cast<int4*>(s_packed);
  if (t < kNumInt4) dst4[t] = src4[t];
  __syncthreads();

  __half2 f0[2], f1[2];
  dq8_mul1<BPW>(s_packed[warp], lane, f0, f1);

  const __half2 n0 = __shfl_down_sync(0xffffffffu, f0[0], 4, 32);
  const __half2 n1 = __shfl_down_sync(0xffffffffu, f0[1], 4, 32);
  const __half2 n2 = __shfl_down_sync(0xffffffffu, f1[0], 4, 32);
  const __half2 n3 = __shfl_down_sync(0xffffffffu, f1[1], 4, 32);

  if (!(lane & 4)) {
    const int r0 = (lane & 3) << 1, r1 = r0 + 1, r2 = r0 + 8, r3 = r0 + 9;
    const int c0 = lane >> 3, c1 = c0 + 4;
    s_tile[r0][warp][c0] = __halves2half2(__low2half(f0[0]), __low2half(n0));
    s_tile[r1][warp][c0] = __halves2half2(__high2half(f0[0]), __high2half(n0));
    s_tile[r2][warp][c0] = __halves2half2(__low2half(f0[1]), __low2half(n1));
    s_tile[r3][warp][c0] = __halves2half2(__high2half(f0[1]), __high2half(n1));
    s_tile[r0][warp][c1] = __halves2half2(__low2half(f1[0]), __low2half(n2));
    s_tile[r1][warp][c1] = __halves2half2(__high2half(f1[0]), __high2half(n2));
    s_tile[r2][warp][c1] = __halves2half2(__low2half(f1[1]), __low2half(n3));
    s_tile[r3][warp][c1] = __halves2half2(__high2half(f1[1]), __high2half(n3));
  }
  __syncthreads();

  if constexpr (!TRANSPOSE_NK) {
    // Store row-major [K, N]: 256 threads write 16 rows x 16 int4s (128 halfs/row)
    const int r = t >> 4, c = t & 15;
    const int4* tile4 = reinterpret_cast<const int4*>(s_tile);
    int4* out4 = reinterpret_cast<int4*>(out) + ((size_t)(kb * 16 + r) * (n_blocks_out * 2) + (size_t)nb8 * 16 + c);
    *out4 = tile4[t];
  } else {
    // Store transposed [N, K]: 128 N-rows x 16 K-cols (2 int4s per N-row = 256 int4s total)
    const __half* tile_h = reinterpret_cast<const __half*>(s_tile);
    const int nr = t >> 1;      // 0..127 (N within 128-col block)
    const int kh = (t & 1) * 8; // 0 or 8 (K within 16-row block)
    __half v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = tile_h[(kh + i) * 128 + nr];
    *reinterpret_cast<int4*>(out + ((size_t)(nb8 * 128 + nr) * K + (size_t)kb * 16 + kh)) =
        *reinterpret_cast<const int4*>(v);
  }
}

template <bool TRANSPOSE_NK>
void launch_reconstruct_impl(const uint16_t* trellis, __half* out, int K, int N_out, int n_block_off,
                             int n_blocks_total, int bpw, cudaStream_t st) {
  dim3 grid(N_out / 128, K / 16);
  dim3 block(256);
  switch (bpw) {
    case 2: k_exl3_reconstruct<2, TRANSPOSE_NK><<<grid, block, 0, st>>>(trellis, out, K, N_out, n_block_off, n_blocks_total); break;
    case 25: k_exl3_reconstruct<25, TRANSPOSE_NK><<<grid, block, 0, st>>>(trellis, out, K, N_out, n_block_off, n_blocks_total); break;
    case 3: k_exl3_reconstruct<3, TRANSPOSE_NK><<<grid, block, 0, st>>>(trellis, out, K, N_out, n_block_off, n_blocks_total); break;
    case 4: k_exl3_reconstruct<4, TRANSPOSE_NK><<<grid, block, 0, st>>>(trellis, out, K, N_out, n_block_off, n_blocks_total); break;
    case 5: k_exl3_reconstruct<5, TRANSPOSE_NK><<<grid, block, 0, st>>>(trellis, out, K, N_out, n_block_off, n_blocks_total); break;
    case 6: k_exl3_reconstruct<6, TRANSPOSE_NK><<<grid, block, 0, st>>>(trellis, out, K, N_out, n_block_off, n_blocks_total); break;
    case 7: k_exl3_reconstruct<7, TRANSPOSE_NK><<<grid, block, 0, st>>>(trellis, out, K, N_out, n_block_off, n_blocks_total); break;
    case 8: k_exl3_reconstruct<8, TRANSPOSE_NK><<<grid, block, 0, st>>>(trellis, out, K, N_out, n_block_off, n_blocks_total); break;
    default: fprintf(stderr, "exl3_reconstruct: unsupported bpw=%d\n", bpw); abort();
  }
  CUDA_CHECK(cudaGetLastError());
}

// =============================================================================================
// 3. Fused EXL3 Decode GEMV (M <= 16, bpw in {2,3,4,5,6,7,8}) with Deterministic Single-Launch Split-K
// - Saturates all 20 Thor SMs even on narrow N (wkv=256, wq_a=640, wo_a=1024, sh_w1=1152, wo_b=5120)!
// - Fixed 2 MiB L2-resident Split-K scratch allocated once before CUDA Graph capture; last split resets
//   done[nb] = 0 so every launch is 100% CUDA-Graph safe and deterministic in summation order!
struct Exl3SplitKBuf {
  static constexpr int kMaxSplitsTot = 256;  // nb * SK <= 256 -> part <= 256 * 16 * 128 * 4 = 2 MiB
  float* part = nullptr;
  int* done = nullptr;
  void init() {
    if (part) return;
    CUDA_CHECK(cudaMalloc(&part, (size_t)kMaxSplitsTot * kMaxRows * 128 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&done, (size_t)kMaxSplitsTot * sizeof(int)));
    CUDA_CHECK(cudaMemset(done, 0, (size_t)kMaxSplitsTot * sizeof(int)));
  }
};

Exl3SplitKBuf& exl3_splitk_buf() {
  static Exl3SplitKBuf b;
  b.init();
  return b;
}

inline int choose_gemv_sk(int nb, int kt) {
  // Split-K for narrow-N matrices (< 40 N-blocks) or short-K sh_w2 (40 N-blocks, kt < 80);
  // large-N (wo_b, wq_b, head) already saturate all 20 Thor SMs at SK=1 with zero reduction overhead!
  if (nb >= 40 && kt >= 80) return 1;
  for (int cand : {32, 16, 8, 4, 2}) {
    if (nb * cand <= Exl3SplitKBuf::kMaxSplitsTot && kt >= cand * 10) return cand;
  }
  return 1;
}

template <int BPW, int RB>
__global__ void __launch_bounds__(256, 4) k_gemv_exl3(const __half* __restrict__ xh, int M,
                                                      const uint16_t* __restrict__ trellis,
                                                      const __half* __restrict__ svh,
                                                      int N, int K, int ld_y,
                                                      float* __restrict__ yf,
                                                      __nv_bfloat16* __restrict__ yb,
                                                      bool add_to_y) {
  constexpr int STAGES = 4;
  constexpr int kK2 = exl3_k2(BPW);
  constexpr int kPackedU16 = 8 * kK2;
  constexpr int kPackedU32 = 4 * kK2;
  constexpr int kTileInt4 = kK2;

  union Smem {
    uint32_t tr[8][STAGES][kPackedU32];
    float out[RB][128];
  };
  __shared__ __align__(128) Smem sm;

  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int nb8 = blockIdx.x;
  const int n_tiles = N >> 4;
  const int k_tiles = K >> 4;
  const size_t row_stride_u16 = (size_t)n_tiles * kPackedU16;
  const uint16_t* const tr_base = trellis + (size_t)(nb8 * 8 + warp) * kPackedU16;

  auto issue_load = [&](int kb, int stg) {
    const uint8_t* src = reinterpret_cast<const uint8_t*>(tr_base + (size_t)kb * row_stride_u16);
    uint8_t* dst = reinterpret_cast<uint8_t*>(sm.tr[warp][stg]);
    if (lane < kTileInt4) cp_async16(dst + lane * 16, src + lane * 16);
    cp_async_commit();
  };

  float acc0[4] = {0.f, 0.f, 0.f, 0.f};
  float acc1[4] = {0.f, 0.f, 0.f, 0.f};

  auto step_mma = [&](int kb, int stg) {
    const int k0 = kb * 16;
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    if constexpr (RB == 1) {
      if (g == 0) {
        const __half* p0 = xh + k0;
        a0 = __ldg(reinterpret_cast<const uint32_t*>(p0 + 2 * t));
        a2 = __ldg(reinterpret_cast<const uint32_t*>(p0 + 8 + 2 * t));
      }
    } else {
      if (g < M) {
        const __half* p0 = xh + (size_t)g * K + k0;
        a0 = __ldg(reinterpret_cast<const uint32_t*>(p0 + 2 * t));
        a2 = __ldg(reinterpret_cast<const uint32_t*>(p0 + 8 + 2 * t));
      }
      if constexpr (RB == 16) {
        if (g + 8 < M) {
          const __half* p1 = xh + (size_t)(g + 8) * K + k0;
          a1 = __ldg(reinterpret_cast<const uint32_t*>(p1 + 2 * t));
          a3 = __ldg(reinterpret_cast<const uint32_t*>(p1 + 8 + 2 * t));
        }
      }
    }
    __half2 f0[2], f1[2];
    dq8_mul1<BPW>(sm.tr[warp][stg], lane, f0, f1);
    mma_f16(acc0, a0, a1, a2, a3,
            *reinterpret_cast<const uint32_t*>(&f0[0]), *reinterpret_cast<const uint32_t*>(&f0[1]));
    mma_f16(acc1, a0, a1, a2, a3,
            *reinterpret_cast<const uint32_t*>(&f1[0]), *reinterpret_cast<const uint32_t*>(&f1[1]));
  };

#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < k_tiles) issue_load(s, s);
  }
  pdl_wait();
  const int main_end = k_tiles - (STAGES - 1);
  for (int kb = 0; kb < main_end; ++kb) {
    issue_load(kb + STAGES - 1, (kb + STAGES - 1) & (STAGES - 1));
    cp_async_wait<STAGES - 1>();
    __syncwarp();
    step_mma(kb, kb & (STAGES - 1));
  }
  for (int kb = max(0, main_end); kb < k_tiles; ++kb) {
    const int rem = k_tiles - 1 - kb;
    if (rem == 2) cp_async_wait<2>();
    else if (rem == 1) cp_async_wait<1>();
    else cp_async_wait<0>();
    __syncwarp();
    step_mma(kb, kb & (STAGES - 1));
  }

  __syncthreads();

  const int c_base = warp * 16;
  if constexpr (RB == 1) {
    if (g == 0) {
      sm.out[0][c_base + 2 * t] = acc0[0];
      sm.out[0][c_base + 2 * t + 1] = acc0[1];
      sm.out[0][c_base + 8 + 2 * t] = acc1[0];
      sm.out[0][c_base + 8 + 2 * t + 1] = acc1[1];
    }
  } else {
    if (g < M) {
      sm.out[g][c_base + 2 * t] = acc0[0];
      sm.out[g][c_base + 2 * t + 1] = acc0[1];
      sm.out[g][c_base + 8 + 2 * t] = acc1[0];
      sm.out[g][c_base + 8 + 2 * t + 1] = acc1[1];
    }
    if constexpr (RB == 16) {
      if (g + 8 < M) {
        sm.out[g + 8][c_base + 2 * t] = acc0[2];
        sm.out[g + 8][c_base + 2 * t + 1] = acc0[3];
        sm.out[g + 8][c_base + 8 + 2 * t] = acc1[2];
        sm.out[g + 8][c_base + 8 + 2 * t + 1] = acc1[3];
      }
    }
  }
  __syncthreads();

  const int n0 = nb8 * 128;
  const int r_lim = (RB == 1) ? 1 : M;
  if (warp >= r_lim) return;
  uint2 sv = {0, 0};
  if (svh) sv = __ldg(reinterpret_cast<const uint2*>(svh + n0 + lane * 4));
  const __half2 s0 = *reinterpret_cast<const __half2*>(&sv.x);
  const __half2 s1 = *reinterpret_cast<const __half2*>(&sv.y);
  const float sf0 = svh ? __half2float(__low2half(s0)) : 1.f;
  const float sf1 = svh ? __half2float(__high2half(s0)) : 1.f;
  const float sf2 = svh ? __half2float(__low2half(s1)) : 1.f;
  const float sf3 = svh ? __half2float(__high2half(s1)) : 1.f;

  for (int r = warp; r < r_lim; r += 8) {
    const float4 fv = *reinterpret_cast<const float4*>(&sm.out[r][lane * 4]);
    float v0 = fv.x, v1 = fv.y, v2 = fv.z, v3 = fv.w;
    had128_warp(v0, v1, v2, v3, lane);
    v0 *= sf0; v1 *= sf1; v2 *= sf2; v3 *= sf3;
    const size_t off = (size_t)r * ld_y + n0 + lane * 4;
    if (yf) {
      if (add_to_y) {
        float4 cur = *reinterpret_cast<const float4*>(yf + off);
        v0 += cur.x; v1 += cur.y; v2 += cur.z; v3 += cur.w;
      }
      *reinterpret_cast<float4*>(yf + off) = make_float4(v0, v1, v2, v3);
    }
    if (yb) {
      uint2 out;
      out.x = pack_bf16x2(v0, v1);
      out.y = pack_bf16x2(v2, v3);
      *reinterpret_cast<uint2*>(yb + off) = out;
    }
  }
}

// Single-launch deterministic Split-K EXL3 GEMV (4-stage cp.async, peeled branch-free K-loop)
template <int BPW, int RB>
__global__ void __launch_bounds__(256, 4) k_gemv_exl3_sk(const __half* __restrict__ xh, int M,
                                                         const uint16_t* __restrict__ trellis,
                                                         const __half* __restrict__ svh,
                                                         int N, int K, int ld_y,
                                                         float* __restrict__ yf,
                                                         __nv_bfloat16* __restrict__ yb,
                                                         bool add_to_y,
                                                         float* __restrict__ part,
                                                         int* __restrict__ done) {
  constexpr int STAGES = 4;
  constexpr int kK2 = exl3_k2(BPW);
  constexpr int kPackedU16 = 8 * kK2;
  constexpr int kPackedU32 = 4 * kK2;
  constexpr int kTileInt4 = kK2;

  union Smem {
    uint32_t tr[8][STAGES][kPackedU32];
    float out[RB][128];
  };
  __shared__ __align__(128) Smem sm;
  __shared__ int s_last;

  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int nb8 = blockIdx.x, sk = blockIdx.y, SK = gridDim.y;
  const int n_tiles = N >> 4;
  const int k_tiles = K >> 4;
  const int kb0 = (sk * k_tiles) / SK;
  const int kb1 = ((sk + 1) * k_tiles) / SK;
  const int k_cnt = kb1 - kb0;
  const size_t row_stride_u16 = (size_t)n_tiles * kPackedU16;
  const uint16_t* const tr_base = trellis + (size_t)(nb8 * 8 + warp) * kPackedU16;

  auto issue_load = [&](int kb, int stg) {
    const uint8_t* src = reinterpret_cast<const uint8_t*>(tr_base + (size_t)kb * row_stride_u16);
    uint8_t* dst = reinterpret_cast<uint8_t*>(sm.tr[warp][stg]);
    if (lane < kTileInt4) cp_async16(dst + lane * 16, src + lane * 16);
    cp_async_commit();
  };

  float acc0[4] = {0.f, 0.f, 0.f, 0.f};
  float acc1[4] = {0.f, 0.f, 0.f, 0.f};

  auto step_mma = [&](int kb, int stg) {
    const int k0 = kb * 16;
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    if constexpr (RB == 1) {
      if (g == 0) {
        const __half* p0 = xh + k0;
        a0 = __ldg(reinterpret_cast<const uint32_t*>(p0 + 2 * t));
        a2 = __ldg(reinterpret_cast<const uint32_t*>(p0 + 8 + 2 * t));
      }
    } else {
      if (g < M) {
        const __half* p0 = xh + (size_t)g * K + k0;
        a0 = __ldg(reinterpret_cast<const uint32_t*>(p0 + 2 * t));
        a2 = __ldg(reinterpret_cast<const uint32_t*>(p0 + 8 + 2 * t));
      }
      if constexpr (RB == 16) {
        if (g + 8 < M) {
          const __half* p1 = xh + (size_t)(g + 8) * K + k0;
          a1 = __ldg(reinterpret_cast<const uint32_t*>(p1 + 2 * t));
          a3 = __ldg(reinterpret_cast<const uint32_t*>(p1 + 8 + 2 * t));
        }
      }
    }
    __half2 f0[2], f1[2];
    dq8_mul1<BPW>(sm.tr[warp][stg], lane, f0, f1);
    mma_f16(acc0, a0, a1, a2, a3,
            *reinterpret_cast<const uint32_t*>(&f0[0]), *reinterpret_cast<const uint32_t*>(&f0[1]));
    mma_f16(acc1, a0, a1, a2, a3,
            *reinterpret_cast<const uint32_t*>(&f1[0]), *reinterpret_cast<const uint32_t*>(&f1[1]));
  };

#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < k_cnt) issue_load(kb0 + s, s);
  }
  pdl_wait();
  const int main_end = k_cnt - (STAGES - 1);
  for (int ki = 0; ki < main_end; ++ki) {
    issue_load(kb0 + ki + STAGES - 1, (ki + STAGES - 1) & (STAGES - 1));
    cp_async_wait<STAGES - 1>();
    __syncwarp();
    step_mma(kb0 + ki, ki & (STAGES - 1));
  }
  for (int ki = max(0, main_end); ki < k_cnt; ++ki) {
    const int rem = k_cnt - 1 - ki;
    if (rem == 2) cp_async_wait<2>();
    else if (rem == 1) cp_async_wait<1>();
    else cp_async_wait<0>();
    __syncwarp();
    step_mma(kb0 + ki, ki & (STAGES - 1));
  }

  __syncthreads();

  const int c_base = warp * 16;
  const int r_lim = (RB == 1) ? 1 : M;
  if constexpr (RB == 1) {
    if (g == 0) {
      sm.out[0][c_base + 2 * t] = acc0[0];
      sm.out[0][c_base + 2 * t + 1] = acc0[1];
      sm.out[0][c_base + 8 + 2 * t] = acc1[0];
      sm.out[0][c_base + 8 + 2 * t + 1] = acc1[1];
    }
  } else {
    if (g < M) {
      sm.out[g][c_base + 2 * t] = acc0[0];
      sm.out[g][c_base + 2 * t + 1] = acc0[1];
      sm.out[g][c_base + 8 + 2 * t] = acc1[0];
      sm.out[g][c_base + 8 + 2 * t + 1] = acc1[1];
    }
    if constexpr (RB == 16) {
      if (g + 8 < M) {
        sm.out[g + 8][c_base + 2 * t] = acc0[2];
        sm.out[g + 8][c_base + 2 * t + 1] = acc0[3];
        sm.out[g + 8][c_base + 8 + 2 * t] = acc1[2];
        sm.out[g + 8][c_base + 8 + 2 * t + 1] = acc1[3];
      }
    }
  }
  __syncthreads();

  for (int r = warp; r < r_lim; r += 8) {
    const float4 fv = *reinterpret_cast<const float4*>(&sm.out[r][lane * 4]);
    const size_t poff = (((size_t)nb8 * SK + sk) * r_lim + r) * 128 + lane * 4;
    __stcg(reinterpret_cast<float4*>(part + poff), fv);
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) s_last = (atomicAdd(&done[nb8], 1) == SK - 1);
  __syncthreads();
  if (!s_last) return;
  if (tid == 0) __stcg(&done[nb8], 0);
  __threadfence();

  if (warp >= r_lim) return;
  const int n0 = nb8 * 128;
  uint2 sv = {0, 0};
  if (svh) sv = __ldg(reinterpret_cast<const uint2*>(svh + n0 + lane * 4));
  const __half2 s0 = *reinterpret_cast<const __half2*>(&sv.x);
  const __half2 s1 = *reinterpret_cast<const __half2*>(&sv.y);
  const float sf0 = svh ? __half2float(__low2half(s0)) : 1.f;
  const float sf1 = svh ? __half2float(__high2half(s0)) : 1.f;
  const float sf2 = svh ? __half2float(__low2half(s1)) : 1.f;
  const float sf3 = svh ? __half2float(__high2half(s1)) : 1.f;

  for (int r = warp; r < r_lim; r += 8) {
    float v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f;
    for (int s = 0; s < SK; ++s) {
      const size_t poff = (((size_t)nb8 * SK + s) * r_lim + r) * 128 + lane * 4;
      const float4 fv = __ldcg(reinterpret_cast<const float4*>(part + poff));
      v0 += fv.x; v1 += fv.y; v2 += fv.z; v3 += fv.w;
    }
    had128_warp(v0, v1, v2, v3, lane);
    v0 *= sf0; v1 *= sf1; v2 *= sf2; v3 *= sf3;
    const size_t off = (size_t)r * ld_y + n0 + lane * 4;
    if (yf) {
      if (add_to_y) {
        float4 cur = *reinterpret_cast<const float4*>(yf + off);
        v0 += cur.x; v1 += cur.y; v2 += cur.z; v3 += cur.w;
      }
      *reinterpret_cast<float4*>(yf + off) = make_float4(v0, v1, v2, v3);
    }
    if (yb) {
      uint2 out;
      out.x = pack_bf16x2(v0, v1);
      out.y = pack_bf16x2(v2, v3);
      *reinterpret_cast<uint2*>(yb + off) = out;
    }
  }
}

// Grouped Split-K EXL3 GEMV (4-stage cp.async, peeled K-loop)
template <int BPW, int RB>
__global__ void __launch_bounds__(256, 4) k_gemv_exl3_grouped_sk(Exl3GroupArgs args, const __half* __restrict__ xh,
                                                                 int G, int M, int N_grp, int K, int ld_y,
                                                                 bool add_to_y, float* __restrict__ part,
                                                                 int* __restrict__ done) {
  constexpr int STAGES = 4;
  constexpr int kK2 = exl3_k2(BPW);
  constexpr int kPackedU16 = 8 * kK2;
  constexpr int kPackedU32 = 4 * kK2;
  constexpr int kTileInt4 = kK2;

  union Smem {
    uint32_t tr[8][STAGES][kPackedU32];
    float out[RB][128];
  };
  __shared__ __align__(128) Smem sm;
  __shared__ int s_last;

  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int nb_grp = N_grp >> 7;
  const int nb_tot = blockIdx.x;
  const int g_id = nb_tot / nb_grp;
  const int nb8 = nb_tot - g_id * nb_grp;
  const int sk = blockIdx.y, SK = gridDim.y;
  const int n_tiles = N_grp >> 4;
  const int k_tiles = K >> 4;
  const int kb0 = (sk * k_tiles) / SK;
  const int kb1 = ((sk + 1) * k_tiles) / SK;
  const int k_cnt = kb1 - kb0;
  const size_t row_stride_u16 = (size_t)n_tiles * kPackedU16;
  const uint16_t* const tr_base = args.trellis[g_id] + (size_t)(nb8 * 8 + warp) * kPackedU16;
  const __half* const xh_g = xh + (size_t)g_id * M * K;

  auto issue_load = [&](int kb, int stg) {
    const uint8_t* src = reinterpret_cast<const uint8_t*>(tr_base + (size_t)kb * row_stride_u16);
    uint8_t* dst = reinterpret_cast<uint8_t*>(sm.tr[warp][stg]);
    if (lane < kTileInt4) cp_async16(dst + lane * 16, src + lane * 16);
    cp_async_commit();
  };

  float acc0[4] = {0.f, 0.f, 0.f, 0.f};
  float acc1[4] = {0.f, 0.f, 0.f, 0.f};

  auto step_mma = [&](int kb, int stg) {
    const int k0 = kb * 16;
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    if constexpr (RB == 1) {
      if (g == 0) {
        const __half* p0 = xh_g + k0;
        a0 = __ldg(reinterpret_cast<const uint32_t*>(p0 + 2 * t));
        a2 = __ldg(reinterpret_cast<const uint32_t*>(p0 + 8 + 2 * t));
      }
    } else {
      if (g < M) {
        const __half* p0 = xh_g + (size_t)g * K + k0;
        a0 = __ldg(reinterpret_cast<const uint32_t*>(p0 + 2 * t));
        a2 = __ldg(reinterpret_cast<const uint32_t*>(p0 + 8 + 2 * t));
      }
      if constexpr (RB == 16) {
        if (g + 8 < M) {
          const __half* p1 = xh_g + (size_t)(g + 8) * K + k0;
          a1 = __ldg(reinterpret_cast<const uint32_t*>(p1 + 2 * t));
          a3 = __ldg(reinterpret_cast<const uint32_t*>(p1 + 8 + 2 * t));
        }
      }
    }
    __half2 f0[2], f1[2];
    dq8_mul1<BPW>(sm.tr[warp][stg], lane, f0, f1);
    mma_f16(acc0, a0, a1, a2, a3,
            *reinterpret_cast<const uint32_t*>(&f0[0]), *reinterpret_cast<const uint32_t*>(&f0[1]));
    mma_f16(acc1, a0, a1, a2, a3,
            *reinterpret_cast<const uint32_t*>(&f1[0]), *reinterpret_cast<const uint32_t*>(&f1[1]));
  };

#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < k_cnt) issue_load(kb0 + s, s);
  }
  pdl_wait();
  const int main_end = k_cnt - (STAGES - 1);
  for (int ki = 0; ki < main_end; ++ki) {
    issue_load(kb0 + ki + STAGES - 1, (ki + STAGES - 1) & (STAGES - 1));
    cp_async_wait<STAGES - 1>();
    __syncwarp();
    step_mma(kb0 + ki, ki & (STAGES - 1));
  }
  for (int ki = max(0, main_end); ki < k_cnt; ++ki) {
    const int rem = k_cnt - 1 - ki;
    if (rem == 2) cp_async_wait<2>();
    else if (rem == 1) cp_async_wait<1>();
    else cp_async_wait<0>();
    __syncwarp();
    step_mma(kb0 + ki, ki & (STAGES - 1));
  }

  __syncthreads();

  const int c_base = warp * 16;
  const int r_lim = (RB == 1) ? 1 : M;
  if constexpr (RB == 1) {
    if (g == 0) {
      sm.out[0][c_base + 2 * t] = acc0[0];
      sm.out[0][c_base + 2 * t + 1] = acc0[1];
      sm.out[0][c_base + 8 + 2 * t] = acc1[0];
      sm.out[0][c_base + 8 + 2 * t + 1] = acc1[1];
    }
  } else {
    if (g < M) {
      sm.out[g][c_base + 2 * t] = acc0[0];
      sm.out[g][c_base + 2 * t + 1] = acc0[1];
      sm.out[g][c_base + 8 + 2 * t] = acc1[0];
      sm.out[g][c_base + 8 + 2 * t + 1] = acc1[1];
    }
    if constexpr (RB == 16) {
      if (g + 8 < M) {
        sm.out[g + 8][c_base + 2 * t] = acc0[2];
        sm.out[g + 8][c_base + 2 * t + 1] = acc0[3];
        sm.out[g + 8][c_base + 8 + 2 * t] = acc1[2];
        sm.out[g + 8][c_base + 8 + 2 * t + 1] = acc1[3];
      }
    }
  }
  __syncthreads();

  if (SK > 1) {
    for (int r = warp; r < r_lim; r += 8) {
      const float4 fv = *reinterpret_cast<const float4*>(&sm.out[r][lane * 4]);
      const size_t poff = (((size_t)nb_tot * SK + sk) * r_lim + r) * 128 + lane * 4;
      __stcg(reinterpret_cast<float4*>(part + poff), fv);
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) s_last = (atomicAdd(&done[nb_tot], 1) == SK - 1);
    __syncthreads();
    if (!s_last) return;
    if (tid == 0) __stcg(&done[nb_tot], 0);
    __threadfence();
  }

  if (warp >= r_lim) return;
  const int n0 = nb8 * 128;
  const __half* svh = args.svh[g_id];
  float* yf = args.yf[g_id];
  __nv_bfloat16* yb = args.yb[g_id];
  uint2 sv = {0, 0};
  if (svh) sv = __ldg(reinterpret_cast<const uint2*>(svh + n0 + lane * 4));
  const __half2 s0 = *reinterpret_cast<const __half2*>(&sv.x);
  const __half2 s1 = *reinterpret_cast<const __half2*>(&sv.y);
  const float sf0 = svh ? __half2float(__low2half(s0)) : 1.f;
  const float sf1 = svh ? __half2float(__high2half(s0)) : 1.f;
  const float sf2 = svh ? __half2float(__low2half(s1)) : 1.f;
  const float sf3 = svh ? __half2float(__high2half(s1)) : 1.f;

  for (int r = warp; r < r_lim; r += 8) {
    float v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f;
    if (SK > 1) {
      for (int s = 0; s < SK; ++s) {
        const size_t poff = (((size_t)nb_tot * SK + s) * r_lim + r) * 128 + lane * 4;
        const float4 fv = __ldcg(reinterpret_cast<const float4*>(part + poff));
        v0 += fv.x; v1 += fv.y; v2 += fv.z; v3 += fv.w;
      }
    } else {
      const float4 fv = *reinterpret_cast<const float4*>(&sm.out[r][lane * 4]);
      v0 = fv.x; v1 = fv.y; v2 = fv.z; v3 = fv.w;
    }
    had128_warp(v0, v1, v2, v3, lane);
    v0 *= sf0; v1 *= sf1; v2 *= sf2; v3 *= sf3;
    const size_t off = (size_t)r * ld_y + n0 + lane * 4;
    if (yf) {
      if (add_to_y) {
        float4 cur = *reinterpret_cast<const float4*>(yf + off);
        v0 += cur.x; v1 += cur.y; v2 += cur.z; v3 += cur.w;
      }
      *reinterpret_cast<float4*>(yf + off) = make_float4(v0, v1, v2, v3);
    }
    if (yb) {
      uint2 out;
      out.x = pack_bf16x2(v0, v1);
      out.y = pack_bf16x2(v2, v3);
      *reinterpret_cast<uint2*>(yb + off) = out;
    }
  }
}

__device__ __forceinline__ float silu_f(float x) { return x / (1.f + __expf(-x)); }

// Fused shared-expert w1 + w3 Split-K + SwiGLU + suh2 + had128 (4-stage cp.async, peeled K-loop)
template <int BPW, int RB>
__global__ void __launch_bounds__(256, 4) k_gemv_exl3_swiglu_sk(
    const __half* __restrict__ xh1, const __half* __restrict__ xh3, int M,
    const uint16_t* __restrict__ w1, const __half* __restrict__ svh1,
    const uint16_t* __restrict__ w3, const __half* __restrict__ svh3,
    const __half* __restrict__ suh2, int I, int D,
    __half* __restrict__ xh_out, float* __restrict__ part, int* __restrict__ done) {
  constexpr int STAGES = 4;
  constexpr int kK2 = exl3_k2(BPW);
  constexpr int kPackedU16 = 8 * kK2;
  constexpr int kPackedU32 = 4 * kK2;
  constexpr int kTileInt4 = kK2;

  union Smem {
    uint32_t tr[8][STAGES][kPackedU32];
    float out[RB][128];
  };
  __shared__ __align__(128) Smem sm;
  __shared__ int s_last;

  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int nb8 = blockIdx.x >> 1;
  const int is_w3 = blockIdx.x & 1;
  const int sk = blockIdx.y, SK = gridDim.y;
  const int n_tiles = I >> 4;
  const int k_tiles = D >> 4;
  const int kb0 = (sk * k_tiles) / SK;
  const int kb1 = ((sk + 1) * k_tiles) / SK;
  const int k_cnt = kb1 - kb0;
  const size_t row_stride_u16 = (size_t)n_tiles * kPackedU16;
  const uint16_t* const tr_base = (is_w3 ? w3 : w1) + (size_t)(nb8 * 8 + warp) * kPackedU16;
  const __half* const xh = is_w3 ? xh3 : xh1;

  auto issue_load = [&](int kb, int stg) {
    const uint8_t* src = reinterpret_cast<const uint8_t*>(tr_base + (size_t)kb * row_stride_u16);
    uint8_t* dst = reinterpret_cast<uint8_t*>(sm.tr[warp][stg]);
    if (lane < kTileInt4) cp_async16(dst + lane * 16, src + lane * 16);
    cp_async_commit();
  };

  float acc0[4] = {0.f, 0.f, 0.f, 0.f};
  float acc1[4] = {0.f, 0.f, 0.f, 0.f};

  auto step_mma = [&](int kb, int stg) {
    const int k0 = kb * 16;
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    if constexpr (RB == 1) {
      if (g == 0) {
        const __half* p0 = xh + k0;
        a0 = __ldg(reinterpret_cast<const uint32_t*>(p0 + 2 * t));
        a2 = __ldg(reinterpret_cast<const uint32_t*>(p0 + 8 + 2 * t));
      }
    } else {
      if (g < M) {
        const __half* p0 = xh + (size_t)g * D + k0;
        a0 = __ldg(reinterpret_cast<const uint32_t*>(p0 + 2 * t));
        a2 = __ldg(reinterpret_cast<const uint32_t*>(p0 + 8 + 2 * t));
      }
      if constexpr (RB == 16) {
        if (g + 8 < M) {
          const __half* p1 = xh + (size_t)(g + 8) * D + k0;
          a1 = __ldg(reinterpret_cast<const uint32_t*>(p1 + 2 * t));
          a3 = __ldg(reinterpret_cast<const uint32_t*>(p1 + 8 + 2 * t));
        }
      }
    }
    __half2 f0[2], f1[2];
    dq8_mul1<BPW>(sm.tr[warp][stg], lane, f0, f1);
    mma_f16(acc0, a0, a1, a2, a3,
            *reinterpret_cast<const uint32_t*>(&f0[0]), *reinterpret_cast<const uint32_t*>(&f0[1]));
    mma_f16(acc1, a0, a1, a2, a3,
            *reinterpret_cast<const uint32_t*>(&f1[0]), *reinterpret_cast<const uint32_t*>(&f1[1]));
  };

#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < k_cnt) issue_load(kb0 + s, s);
  }
  pdl_wait();
  const int main_end = k_cnt - (STAGES - 1);
  for (int ki = 0; ki < main_end; ++ki) {
    issue_load(kb0 + ki + STAGES - 1, (ki + STAGES - 1) & (STAGES - 1));
    cp_async_wait<STAGES - 1>();
    __syncwarp();
    step_mma(kb0 + ki, ki & (STAGES - 1));
  }
  for (int ki = max(0, main_end); ki < k_cnt; ++ki) {
    const int rem = k_cnt - 1 - ki;
    if (rem == 2) cp_async_wait<2>();
    else if (rem == 1) cp_async_wait<1>();
    else cp_async_wait<0>();
    __syncwarp();
    step_mma(kb0 + ki, ki & (STAGES - 1));
  }

  __syncthreads();

  const int c_base = warp * 16;
  const int r_lim = (RB == 1) ? 1 : M;
  if constexpr (RB == 1) {
    if (g == 0) {
      sm.out[0][c_base + 2 * t] = acc0[0];
      sm.out[0][c_base + 2 * t + 1] = acc0[1];
      sm.out[0][c_base + 8 + 2 * t] = acc1[0];
      sm.out[0][c_base + 8 + 2 * t + 1] = acc1[1];
    }
  } else {
    if (g < M) {
      sm.out[g][c_base + 2 * t] = acc0[0];
      sm.out[g][c_base + 2 * t + 1] = acc0[1];
      sm.out[g][c_base + 8 + 2 * t] = acc1[0];
      sm.out[g][c_base + 8 + 2 * t + 1] = acc1[1];
    }
    if constexpr (RB == 16) {
      if (g + 8 < M) {
        sm.out[g + 8][c_base + 2 * t] = acc0[2];
        sm.out[g + 8][c_base + 2 * t + 1] = acc0[3];
        sm.out[g + 8][c_base + 8 + 2 * t] = acc1[2];
        sm.out[g + 8][c_base + 8 + 2 * t + 1] = acc1[3];
      }
    }
  }
  __syncthreads();

  for (int r = warp; r < r_lim; r += 8) {
    const float4 fv = *reinterpret_cast<const float4*>(&sm.out[r][lane * 4]);
    const size_t poff = ((((size_t)nb8 * 2 + is_w3) * SK + sk) * r_lim + r) * 128 + lane * 4;
    __stcg(reinterpret_cast<float4*>(part + poff), fv);
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) s_last = (atomicAdd(&done[nb8], 1) == 2 * SK - 1);
  __syncthreads();
  if (!s_last) return;
  if (tid == 0) __stcg(&done[nb8], 0);
  __threadfence();
  pdl_launch_dependents();

  if (warp >= r_lim) return;
  const int n0 = nb8 * 128;
  const size_t soff = (size_t)n0 + lane * 4;
  // Keep scales packed as uint2 (6 regs vs 12 floats) so RB=8/16 compile with 0 register spills!
  const uint2 v1 = __ldg(reinterpret_cast<const uint2*>(svh1 + soff));
  const uint2 v3 = __ldg(reinterpret_cast<const uint2*>(svh3 + soff));
  const uint2 v2 = __ldg(reinterpret_cast<const uint2*>(suh2 + soff));

  for (int r = warp; r < r_lim; r += 8) {
    float g0 = 0.f, g1 = 0.f, g2 = 0.f, g3 = 0.f;
    float u0 = 0.f, u1 = 0.f, u2 = 0.f, u3 = 0.f;
    for (int s = 0; s < SK; ++s) {
      const size_t pg = ((((size_t)nb8 * 2 + 0) * SK + s) * r_lim + r) * 128 + lane * 4;
      const size_t pu = ((((size_t)nb8 * 2 + 1) * SK + s) * r_lim + r) * 128 + lane * 4;
      const float4 fg = __ldcg(reinterpret_cast<const float4*>(part + pg));
      const float4 fu = __ldcg(reinterpret_cast<const float4*>(part + pu));
      g0 += fg.x; g1 += fg.y; g2 += fg.z; g3 += fg.w;
      u0 += fu.x; u1 += fu.y; u2 += fu.z; u3 += fu.w;
    }
    had128_warp(g0, g1, g2, g3, lane);
    had128_warp(u0, u1, u2, u3, lane);
    const __half2 h1_0 = *reinterpret_cast<const __half2*>(&v1.x), h1_1 = *reinterpret_cast<const __half2*>(&v1.y);
    const __half2 h3_0 = *reinterpret_cast<const __half2*>(&v3.x), h3_1 = *reinterpret_cast<const __half2*>(&v3.y);
    const __half2 h2_0 = *reinterpret_cast<const __half2*>(&v2.x), h2_1 = *reinterpret_cast<const __half2*>(&v2.y);
    float h0 = silu_f(__bfloat162float(__float2bfloat16_rn(g0 * __half2float(__low2half(h1_0))))) *
               __bfloat162float(__float2bfloat16_rn(u0 * __half2float(__low2half(h3_0)))) * __half2float(__low2half(h2_0));
    float h1 = silu_f(__bfloat162float(__float2bfloat16_rn(g1 * __half2float(__high2half(h1_0))))) *
               __bfloat162float(__float2bfloat16_rn(u1 * __half2float(__high2half(h3_0)))) * __half2float(__high2half(h2_0));
    float h2 = silu_f(__bfloat162float(__float2bfloat16_rn(g2 * __half2float(__low2half(h1_1))))) *
               __bfloat162float(__float2bfloat16_rn(u2 * __half2float(__low2half(h3_1)))) * __half2float(__low2half(h2_1));
    float h3 = silu_f(__bfloat162float(__float2bfloat16_rn(g3 * __half2float(__high2half(h1_1))))) *
               __bfloat162float(__float2bfloat16_rn(u3 * __half2float(__high2half(h3_1)))) * __half2float(__high2half(h2_1));
    had128_warp(h0, h1, h2, h3, lane);
    __half2 ho0 = __floats2half2_rn(h0, h1), ho1 = __floats2half2_rn(h2, h3);
    const size_t ooff = (size_t)r * I + n0 + lane * 4;
    *reinterpret_cast<uint2*>(xh_out + ooff) = make_uint2(*reinterpret_cast<uint32_t*>(&ho0), *reinterpret_cast<uint32_t*>(&ho1));
  }
}

struct Exl3PairArgs {
  const uint16_t* trellis[2];
  const __half* svh[2];
  __nv_bfloat16* yb[2];
  int N[2];
};

// Fused pair Split-K EXL3 GEMV (arbitrary N0, N1 multiples of 128, same K & BPW; e.g. wq_a + wkv)
template <int BPW, int RB>
__global__ void __launch_bounds__(256, 4) k_gemv_exl3_pair_sk(Exl3PairArgs args, const __half* __restrict__ xh0,
                                                              const __half* __restrict__ xh1, int M, int K,
                                                              int nb0, float* __restrict__ part,
                                                              int* __restrict__ done) {
  constexpr int STAGES = 4;
  constexpr int kK2 = exl3_k2(BPW);
  constexpr int kPackedU16 = 8 * kK2;
  constexpr int kPackedU32 = 4 * kK2;
  constexpr int kTileInt4 = kK2;

  union Smem {
    uint32_t tr[8][STAGES][kPackedU32];
    float out[RB][128];
  };
  __shared__ __align__(128) Smem sm;
  __shared__ int s_last;

  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int nb_tot = blockIdx.x;
  const int which = nb_tot >= nb0 ? 1 : 0;
  const int nb8 = which ? (nb_tot - nb0) : nb_tot;
  const int N = args.N[which];
  const int sk = blockIdx.y, SK = gridDim.y;
  const int n_tiles = N >> 4;
  const int k_tiles = K >> 4;
  const int kb0 = (sk * k_tiles) / SK;
  const int kb1 = ((sk + 1) * k_tiles) / SK;
  const int k_cnt = kb1 - kb0;
  const size_t row_stride_u16 = (size_t)n_tiles * kPackedU16;
  const uint16_t* const tr_base = args.trellis[which] + (size_t)(nb8 * 8 + warp) * kPackedU16;
  const __half* const xh = which ? xh1 : xh0;

  auto issue_load = [&](int kb, int stg) {
    const uint8_t* src = reinterpret_cast<const uint8_t*>(tr_base + (size_t)kb * row_stride_u16);
    uint8_t* dst = reinterpret_cast<uint8_t*>(sm.tr[warp][stg]);
    if (lane < kTileInt4) cp_async16(dst + lane * 16, src + lane * 16);
    cp_async_commit();
  };

  float acc0[4] = {0.f, 0.f, 0.f, 0.f};
  float acc1[4] = {0.f, 0.f, 0.f, 0.f};

  auto step_mma = [&](int kb, int stg) {
    const int k0 = kb * 16;
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    if constexpr (RB == 1) {
      if (g == 0) {
        const __half* p0 = xh + k0;
        a0 = __ldg(reinterpret_cast<const uint32_t*>(p0 + 2 * t));
        a2 = __ldg(reinterpret_cast<const uint32_t*>(p0 + 8 + 2 * t));
      }
    } else {
      if (g < M) {
        const __half* p0 = xh + (size_t)g * K + k0;
        a0 = __ldg(reinterpret_cast<const uint32_t*>(p0 + 2 * t));
        a2 = __ldg(reinterpret_cast<const uint32_t*>(p0 + 8 + 2 * t));
      }
      if constexpr (RB == 16) {
        if (g + 8 < M) {
          const __half* p1 = xh + (size_t)(g + 8) * K + k0;
          a1 = __ldg(reinterpret_cast<const uint32_t*>(p1 + 2 * t));
          a3 = __ldg(reinterpret_cast<const uint32_t*>(p1 + 8 + 2 * t));
        }
      }
    }
    __half2 f0[2], f1[2];
    dq8_mul1<BPW>(sm.tr[warp][stg], lane, f0, f1);
    mma_f16(acc0, a0, a1, a2, a3,
            *reinterpret_cast<const uint32_t*>(&f0[0]), *reinterpret_cast<const uint32_t*>(&f0[1]));
    mma_f16(acc1, a0, a1, a2, a3,
            *reinterpret_cast<const uint32_t*>(&f1[0]), *reinterpret_cast<const uint32_t*>(&f1[1]));
  };

#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < k_cnt) issue_load(kb0 + s, s);
  }
  pdl_wait();
  const int main_end = k_cnt - (STAGES - 1);
  for (int ki = 0; ki < main_end; ++ki) {
    issue_load(kb0 + ki + STAGES - 1, (ki + STAGES - 1) & (STAGES - 1));
    cp_async_wait<STAGES - 1>();
    __syncwarp();
    step_mma(kb0 + ki, ki & (STAGES - 1));
  }
  for (int ki = max(0, main_end); ki < k_cnt; ++ki) {
    const int rem = k_cnt - 1 - ki;
    if (rem == 2) cp_async_wait<2>();
    else if (rem == 1) cp_async_wait<1>();
    else cp_async_wait<0>();
    __syncwarp();
    step_mma(kb0 + ki, ki & (STAGES - 1));
  }

  __syncthreads();

  const int c_base = warp * 16;
  const int r_lim = (RB == 1) ? 1 : M;
  if constexpr (RB == 1) {
    if (g == 0) {
      sm.out[0][c_base + 2 * t] = acc0[0];
      sm.out[0][c_base + 2 * t + 1] = acc0[1];
      sm.out[0][c_base + 8 + 2 * t] = acc1[0];
      sm.out[0][c_base + 8 + 2 * t + 1] = acc1[1];
    }
  } else {
    if (g < M) {
      sm.out[g][c_base + 2 * t] = acc0[0];
      sm.out[g][c_base + 2 * t + 1] = acc0[1];
      sm.out[g][c_base + 8 + 2 * t] = acc1[0];
      sm.out[g][c_base + 8 + 2 * t + 1] = acc1[1];
    }
    if constexpr (RB == 16) {
      if (g + 8 < M) {
        sm.out[g + 8][c_base + 2 * t] = acc0[2];
        sm.out[g + 8][c_base + 2 * t + 1] = acc0[3];
        sm.out[g + 8][c_base + 8 + 2 * t] = acc1[2];
        sm.out[g + 8][c_base + 8 + 2 * t + 1] = acc1[3];
      }
    }
  }
  __syncthreads();

  for (int r = warp; r < r_lim; r += 8) {
    const float4 fv = *reinterpret_cast<const float4*>(&sm.out[r][lane * 4]);
    const size_t poff = (((size_t)nb_tot * SK + sk) * r_lim + r) * 128 + lane * 4;
    __stcg(reinterpret_cast<float4*>(part + poff), fv);
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) s_last = (atomicAdd(&done[nb_tot], 1) == SK - 1);
  __syncthreads();
  if (!s_last) return;
  if (tid == 0) __stcg(&done[nb_tot], 0);
  __threadfence();

  if (warp >= r_lim) return;
  const int n0 = nb8 * 128;
  const __half* const svh = args.svh[which];
  __nv_bfloat16* const yb = args.yb[which];
  uint2 sv = {0, 0};
  if (svh) sv = __ldg(reinterpret_cast<const uint2*>(svh + n0 + lane * 4));
  const __half2 s0 = *reinterpret_cast<const __half2*>(&sv.x);
  const __half2 s1 = *reinterpret_cast<const __half2*>(&sv.y);
  const float sf0 = svh ? __half2float(__low2half(s0)) : 1.f;
  const float sf1 = svh ? __half2float(__high2half(s0)) : 1.f;
  const float sf2 = svh ? __half2float(__low2half(s1)) : 1.f;
  const float sf3 = svh ? __half2float(__high2half(s1)) : 1.f;

  for (int r = warp; r < r_lim; r += 8) {
    float v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f;
    for (int s = 0; s < SK; ++s) {
      const size_t poff = (((size_t)nb_tot * SK + s) * r_lim + r) * 128 + lane * 4;
      const float4 fv = __ldcg(reinterpret_cast<const float4*>(part + poff));
      v0 += fv.x; v1 += fv.y; v2 += fv.z; v3 += fv.w;
    }
    had128_warp(v0, v1, v2, v3, lane);
    v0 *= sf0; v1 *= sf1; v2 *= sf2; v3 *= sf3;
    const size_t off = (size_t)r * N + n0 + lane * 4;
    uint2 out;
    out.x = pack_bf16x2(v0, v1);
    out.y = pack_bf16x2(v2, v3);
    *reinterpret_cast<uint2*>(yb + off) = out;
  }
}

template <int RB>
void dispatch_gemv_exl3_pair(const Exl3PairArgs& args, const __half* xh0, const __half* xh1, int M, int K,
                             int bpw, cudaStream_t st) {
  const int nb0 = args.N[0] / 128;
  const int nb_tot = nb0 + args.N[1] / 128;
  const int sk = choose_gemv_sk(nb_tot, K / 16);
  Exl3SplitKBuf& sb = exl3_splitk_buf();
  dim3 grid(nb_tot, sk), block(256);
  switch (bpw) {
    case 2: launch_pdl(k_gemv_exl3_pair_sk<2, RB>, grid, block, 0, st, true, args, xh0, xh1, M, K, nb0, sb.part, sb.done); break;
    case 25: launch_pdl(k_gemv_exl3_pair_sk<25, RB>, grid, block, 0, st, true, args, xh0, xh1, M, K, nb0, sb.part, sb.done); break;
    case 3: launch_pdl(k_gemv_exl3_pair_sk<3, RB>, grid, block, 0, st, true, args, xh0, xh1, M, K, nb0, sb.part, sb.done); break;
    case 4: launch_pdl(k_gemv_exl3_pair_sk<4, RB>, grid, block, 0, st, true, args, xh0, xh1, M, K, nb0, sb.part, sb.done); break;
    case 5: launch_pdl(k_gemv_exl3_pair_sk<5, RB>, grid, block, 0, st, true, args, xh0, xh1, M, K, nb0, sb.part, sb.done); break;
    case 6: launch_pdl(k_gemv_exl3_pair_sk<6, RB>, grid, block, 0, st, true, args, xh0, xh1, M, K, nb0, sb.part, sb.done); break;
    case 7: launch_pdl(k_gemv_exl3_pair_sk<7, RB>, grid, block, 0, st, true, args, xh0, xh1, M, K, nb0, sb.part, sb.done); break;
    case 8: launch_pdl(k_gemv_exl3_pair_sk<8, RB>, grid, block, 0, st, true, args, xh0, xh1, M, K, nb0, sb.part, sb.done); break;
    default: fprintf(stderr, "gemv_exl3_pair: unsupported bpw=%d\n", bpw); abort();
  }
}

template <int RB>
void dispatch_gemv_exl3(const __half* xh, int M, const uint16_t* trellis, const __half* svh,
                        int N, int K, int ld_y, int bpw, float* yf, __nv_bfloat16* yb, bool add_to_y, cudaStream_t st) {
  const int nb = N / 128;
  const int sk = choose_gemv_sk(nb, K / 16);
  if (sk == 1) {
    dim3 grid(nb), block(256);
    switch (bpw) {
      case 2: launch_pdl(k_gemv_exl3<2, RB>, grid, block, 0, st, true, xh, M, trellis, svh, N, K, ld_y, yf, yb, add_to_y); break;
      case 25: launch_pdl(k_gemv_exl3<25, RB>, grid, block, 0, st, true, xh, M, trellis, svh, N, K, ld_y, yf, yb, add_to_y); break;
      case 3: launch_pdl(k_gemv_exl3<3, RB>, grid, block, 0, st, true, xh, M, trellis, svh, N, K, ld_y, yf, yb, add_to_y); break;
      case 4: launch_pdl(k_gemv_exl3<4, RB>, grid, block, 0, st, true, xh, M, trellis, svh, N, K, ld_y, yf, yb, add_to_y); break;
      case 5: launch_pdl(k_gemv_exl3<5, RB>, grid, block, 0, st, true, xh, M, trellis, svh, N, K, ld_y, yf, yb, add_to_y); break;
      case 6: launch_pdl(k_gemv_exl3<6, RB>, grid, block, 0, st, true, xh, M, trellis, svh, N, K, ld_y, yf, yb, add_to_y); break;
      case 7: launch_pdl(k_gemv_exl3<7, RB>, grid, block, 0, st, true, xh, M, trellis, svh, N, K, ld_y, yf, yb, add_to_y); break;
      case 8: launch_pdl(k_gemv_exl3<8, RB>, grid, block, 0, st, true, xh, M, trellis, svh, N, K, ld_y, yf, yb, add_to_y); break;
      default: fprintf(stderr, "gemv_exl3: unsupported bpw=%d\n", bpw); abort();
    }
  } else {
    Exl3SplitKBuf& sb = exl3_splitk_buf();
    dim3 grid(nb, sk), block(256);
    switch (bpw) {
      case 2: launch_pdl(k_gemv_exl3_sk<2, RB>, grid, block, 0, st, true, xh, M, trellis, svh, N, K, ld_y, yf, yb, add_to_y, sb.part, sb.done); break;
      case 25: launch_pdl(k_gemv_exl3_sk<25, RB>, grid, block, 0, st, true, xh, M, trellis, svh, N, K, ld_y, yf, yb, add_to_y, sb.part, sb.done); break;
      case 3: launch_pdl(k_gemv_exl3_sk<3, RB>, grid, block, 0, st, true, xh, M, trellis, svh, N, K, ld_y, yf, yb, add_to_y, sb.part, sb.done); break;
      case 4: launch_pdl(k_gemv_exl3_sk<4, RB>, grid, block, 0, st, true, xh, M, trellis, svh, N, K, ld_y, yf, yb, add_to_y, sb.part, sb.done); break;
      case 5: launch_pdl(k_gemv_exl3_sk<5, RB>, grid, block, 0, st, true, xh, M, trellis, svh, N, K, ld_y, yf, yb, add_to_y, sb.part, sb.done); break;
      case 6: launch_pdl(k_gemv_exl3_sk<6, RB>, grid, block, 0, st, true, xh, M, trellis, svh, N, K, ld_y, yf, yb, add_to_y, sb.part, sb.done); break;
      case 7: launch_pdl(k_gemv_exl3_sk<7, RB>, grid, block, 0, st, true, xh, M, trellis, svh, N, K, ld_y, yf, yb, add_to_y, sb.part, sb.done); break;
      case 8: launch_pdl(k_gemv_exl3_sk<8, RB>, grid, block, 0, st, true, xh, M, trellis, svh, N, K, ld_y, yf, yb, add_to_y, sb.part, sb.done); break;
      default: fprintf(stderr, "gemv_exl3: unsupported bpw=%d\n", bpw); abort();
    }
  }
}

template <int RB>
void dispatch_gemv_exl3_grouped(const Exl3GroupArgs& args, const __half* xh, int G, int M, int N_grp, int K,
                                int ld_y, int bpw, bool add_to_y, cudaStream_t st) {
  const int nb_tot = G * (N_grp / 128);
  const int sk = choose_gemv_sk(nb_tot, K / 16);
  Exl3SplitKBuf& sb = exl3_splitk_buf();
  dim3 grid(nb_tot, sk), block(256);
  switch (bpw) {
    case 2: launch_pdl(k_gemv_exl3_grouped_sk<2, RB>, grid, block, 0, st, true, args, xh, G, M, N_grp, K, ld_y, add_to_y, sb.part, sb.done); break;
    case 25: launch_pdl(k_gemv_exl3_grouped_sk<25, RB>, grid, block, 0, st, true, args, xh, G, M, N_grp, K, ld_y, add_to_y, sb.part, sb.done); break;
    case 3: launch_pdl(k_gemv_exl3_grouped_sk<3, RB>, grid, block, 0, st, true, args, xh, G, M, N_grp, K, ld_y, add_to_y, sb.part, sb.done); break;
    case 4: launch_pdl(k_gemv_exl3_grouped_sk<4, RB>, grid, block, 0, st, true, args, xh, G, M, N_grp, K, ld_y, add_to_y, sb.part, sb.done); break;
    case 5: launch_pdl(k_gemv_exl3_grouped_sk<5, RB>, grid, block, 0, st, true, args, xh, G, M, N_grp, K, ld_y, add_to_y, sb.part, sb.done); break;
    case 6: launch_pdl(k_gemv_exl3_grouped_sk<6, RB>, grid, block, 0, st, true, args, xh, G, M, N_grp, K, ld_y, add_to_y, sb.part, sb.done); break;
    case 7: launch_pdl(k_gemv_exl3_grouped_sk<7, RB>, grid, block, 0, st, true, args, xh, G, M, N_grp, K, ld_y, add_to_y, sb.part, sb.done); break;
    case 8: launch_pdl(k_gemv_exl3_grouped_sk<8, RB>, grid, block, 0, st, true, args, xh, G, M, N_grp, K, ld_y, add_to_y, sb.part, sb.done); break;
    default: fprintf(stderr, "gemv_exl3_grouped: unsupported bpw=%d\n", bpw); abort();
  }
}

template <int RB>
void dispatch_gemv_exl3_swiglu(const __half* xh1, const __half* xh3, int M,
                               const uint16_t* w1, const __half* svh1,
                               const uint16_t* w3, const __half* svh3,
                               const __half* suh2, int I, int D, int bpw, __half* xh_out, cudaStream_t st) {
  const int nb2 = 2 * (I / 128);
  const int sk = choose_gemv_sk(nb2, D / 16);
  Exl3SplitKBuf& sb = exl3_splitk_buf();
  dim3 grid(nb2, sk), block(256);
  switch (bpw) {
    case 2: launch_pdl(k_gemv_exl3_swiglu_sk<2, RB>, grid, block, 0, st, true, xh1, xh3, M, w1, svh1, w3, svh3, suh2, I, D, xh_out, sb.part, sb.done); break;
    case 25: launch_pdl(k_gemv_exl3_swiglu_sk<25, RB>, grid, block, 0, st, true, xh1, xh3, M, w1, svh1, w3, svh3, suh2, I, D, xh_out, sb.part, sb.done); break;
    case 3: launch_pdl(k_gemv_exl3_swiglu_sk<3, RB>, grid, block, 0, st, true, xh1, xh3, M, w1, svh1, w3, svh3, suh2, I, D, xh_out, sb.part, sb.done); break;
    case 4: launch_pdl(k_gemv_exl3_swiglu_sk<4, RB>, grid, block, 0, st, true, xh1, xh3, M, w1, svh1, w3, svh3, suh2, I, D, xh_out, sb.part, sb.done); break;
    case 5: launch_pdl(k_gemv_exl3_swiglu_sk<5, RB>, grid, block, 0, st, true, xh1, xh3, M, w1, svh1, w3, svh3, suh2, I, D, xh_out, sb.part, sb.done); break;
    case 6: launch_pdl(k_gemv_exl3_swiglu_sk<6, RB>, grid, block, 0, st, true, xh1, xh3, M, w1, svh1, w3, svh3, suh2, I, D, xh_out, sb.part, sb.done); break;
    case 7: launch_pdl(k_gemv_exl3_swiglu_sk<7, RB>, grid, block, 0, st, true, xh1, xh3, M, w1, svh1, w3, svh3, suh2, I, D, xh_out, sb.part, sb.done); break;
    case 8: launch_pdl(k_gemv_exl3_swiglu_sk<8, RB>, grid, block, 0, st, true, xh1, xh3, M, w1, svh1, w3, svh3, suh2, I, D, xh_out, sb.part, sb.done); break;
    default: fprintf(stderr, "gemv_exl3_swiglu: unsupported bpw=%d\n", bpw); abort();
  }
}

// =============================================================================================
// 4. Routed EXL3 MoE Decode (M <= 16, bpw in {2, 3}, arbitrary I % 128 == 0, D % 128 == 0)
// Deduplicates active experts into slots [0..nslots-1], fuses w1+w3 + SwiGLU*rw + suh2 + had128
// into a single up kernel so k_moe_exl3_down reads pre-Hadamard activations straight from L2!
struct Exl3MoeWs {
  int* slot_e;       // [kMaxUnion] expert id per slot
  int* slot_cnt;     // [kMaxUnion] number of rows routed to this slot
  int* slot_rows;    // [kMaxUnion * kMaxRows] token row index
  float* slot_wts;   // [kMaxUnion * kMaxRows] routing weight
  int* row_slots;    // [kMaxRows * kTopK] sorted by expert id: slot id for (m, k)
  int* row_pos;      // [kMaxRows * kTopK] local row index inside slot
  int* nslots;       // [1]
  int* up_done;      // [kMaxUnion * (I / 128)] deterministic Split-K completion counters
  float* up_part;    // [max(kMaxUnion * 2 * kMaxRows, 24 * 2 * 4 * 4) * I] L2-resident Split-K partials
  __half* xh1;       // [kMaxUnion * kMaxRows * D] (for up w1)
  __half* xh3;       // [kMaxUnion * kMaxRows * D] (for up w3)
  __half* hh;        // [kMaxUnion * kMaxRows * I] (post-SwiGLU*rw, pre-Hadamard for w2!)
  float* dout;       // [kMaxUnion * kMaxRows * D] (down output per slot)
  size_t bytes;
};

Exl3MoeWs carve_moe_exl3(void* base, int D, int I) {
  auto* p = static_cast<uint8_t*>(base);
  size_t off = 0;
  auto alloc = [&](size_t n) -> void* {
    off = (off + 255) & ~size_t(255);
    void* r = p ? p + off : nullptr;
    off += n;
    return r;
  };
  const size_t ncb = (size_t)(I / 128);
  const size_t up_part_elems = std::max<size_t>((size_t)kMaxUnion * 2 * kMaxRows * I, (size_t)24 * 2 * 4 * 4 * I);
  Exl3MoeWs w{};
  w.slot_e = (int*)alloc(kMaxUnion * sizeof(int));
  w.slot_cnt = (int*)alloc(kMaxUnion * sizeof(int));
  w.slot_rows = (int*)alloc(kMaxUnion * kMaxRows * sizeof(int));
  w.slot_wts = (float*)alloc(kMaxUnion * kMaxRows * sizeof(float));
  w.row_slots = (int*)alloc(kMaxRows * kTopK * sizeof(int));
  w.row_pos = (int*)alloc(kMaxRows * kTopK * sizeof(int));
  w.nslots = (int*)alloc(sizeof(int));
  w.up_done = (int*)alloc((size_t)kMaxUnion * ncb * sizeof(int));
  w.up_part = (float*)alloc(up_part_elems * sizeof(float));
  w.xh1 = (__half*)alloc((size_t)kMaxUnion * kMaxRows * D * sizeof(__half));
  w.xh3 = (__half*)alloc((size_t)kMaxUnion * kMaxRows * D * sizeof(__half));
  w.hh = (__half*)alloc((size_t)kMaxUnion * kMaxRows * I * sizeof(__half));
  w.dout = (float*)alloc((size_t)kMaxUnion * kMaxRows * D * sizeof(float));
  w.bytes = (off + 255) & ~size_t(255);
  return w;
}

__global__ void k_moe_exl3_plan(const int* __restrict__ idx, const float* __restrict__ wts, int M, int ncb, Exl3MoeWs ws) {
  if (threadIdx.x == 0) {
    int ns = 0;
    int se[kMaxUnion], sc[kMaxUnion];
    for (int m = 0; m < M; ++m) {
      int ex[kTopK];
      float rw[kTopK];
      for (int k = 0; k < kTopK; ++k) ex[k] = idx[m * kTopK + k], rw[k] = wts[m * kTopK + k];
      for (int i = 1; i < kTopK; ++i)
        for (int j = i; j > 0; --j)
          if (ex[j] < ex[j - 1]) {
            int te = ex[j]; ex[j] = ex[j - 1]; ex[j - 1] = te;
            float tw = rw[j]; rw[j] = rw[j - 1]; rw[j - 1] = tw;
          }
      for (int k = 0; k < kTopK; ++k) {
        if (rw[k] == 0.f) {
          ws.row_slots[m * kTopK + k] = -1;
          ws.row_pos[m * kTopK + k] = 0;
          continue;
        }
        int s = -1;
        for (int i = 0; i < ns; ++i) if (se[i] == ex[k]) { s = i; break; }
        if (s < 0) {
          s = ns++;
          se[s] = ex[k];
          sc[s] = 0;
        }
        int pos = sc[s]++;
        ws.slot_rows[s * kMaxRows + pos] = m;
        ws.slot_wts[s * kMaxRows + pos] = rw[k];
        ws.row_slots[m * kTopK + k] = s;
        ws.row_pos[m * kTopK + k] = pos;
      }
    }
    for (int s = 0; s < ns; ++s) {
      ws.slot_e[s] = se[s];
      ws.slot_cnt[s] = sc[s];
    }
    *ws.nslots = ns;
  }
  __syncthreads();
  const int tot = (*ws.nslots) * ncb;
  for (int i = threadIdx.x; i < tot; i += blockDim.x) ws.up_done[i] = 0;
}

// Compute xh1 = had128(x * suh1[e]) and xh3 = had128(x * suh3[e]) for each active slot's rows (8 warps/CTA)
__global__ void __launch_bounds__(256) k_moe_exl3_pre(const __nv_bfloat16* __restrict__ x, const __half* __restrict__ suh1,
                                                      const __half* __restrict__ suh3, int D, Exl3MoeWs ws) {
  const int slot = blockIdx.y;
  if (slot >= *ws.nslots) return;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int blk = blockIdx.x * 8 + warp;
  if (blk * 128 >= D) return;
  const int e = ws.slot_e[slot];
  const int cnt = ws.slot_cnt[slot];
  pdl_launch_dependents();
  const uint2 s1v = __ldg(reinterpret_cast<const uint2*>(suh1 + (size_t)e * D + blk * 128 + lane * 4));
  const uint2 s3v = __ldg(reinterpret_cast<const uint2*>(suh3 + (size_t)e * D + blk * 128 + lane * 4));
  const __half2 s1_0 = *reinterpret_cast<const __half2*>(&s1v.x), s1_1 = *reinterpret_cast<const __half2*>(&s1v.y);
  const __half2 s3_0 = *reinterpret_cast<const __half2*>(&s3v.x), s3_1 = *reinterpret_cast<const __half2*>(&s3v.y);
  const float a0 = __half2float(__low2half(s1_0)), a1 = __half2float(__high2half(s1_0));
  const float a2 = __half2float(__low2half(s1_1)), a3 = __half2float(__high2half(s1_1));
  const float b0 = __half2float(__low2half(s3_0)), b1 = __half2float(__high2half(s3_0));
  const float b2 = __half2float(__low2half(s3_1)), b3 = __half2float(__high2half(s3_1));

  for (int r = 0; r < cnt; ++r) {
    const int m = ws.slot_rows[slot * kMaxRows + r];
    const uint2 xv = __ldg(reinterpret_cast<const uint2*>(x + (size_t)m * D + blk * 128 + lane * 4));
    const __nv_bfloat162 x0 = *reinterpret_cast<const __nv_bfloat162*>(&xv.x);
    const __nv_bfloat162 x1 = *reinterpret_cast<const __nv_bfloat162*>(&xv.y);
    const float f0 = __bfloat162float(__low2bfloat16(x0)), f1 = __bfloat162float(__high2bfloat16(x0));
    const float f2 = __bfloat162float(__low2bfloat16(x1)), f3 = __bfloat162float(__high2bfloat16(x1));
    float u0 = f0 * a0, u1 = f1 * a1, u2 = f2 * a2, u3 = f3 * a3;
    float v0 = f0 * b0, v1 = f1 * b1, v2 = f2 * b2, v3 = f3 * b3;
    had128_warp(u0, u1, u2, u3, lane);
    had128_warp(v0, v1, v2, v3, lane);
    const size_t dst_off = ((size_t)slot * kMaxRows + r) * D + blk * 128 + lane * 4;
    __half2 ho0 = __floats2half2_rn(u0, u1), ho1 = __floats2half2_rn(u2, u3);
    *reinterpret_cast<uint2*>(ws.xh1 + dst_off) = make_uint2(*reinterpret_cast<uint32_t*>(&ho0), *reinterpret_cast<uint32_t*>(&ho1));
    ho0 = __floats2half2_rn(v0, v1), ho1 = __floats2half2_rn(v2, v3);
    *reinterpret_cast<uint2*>(ws.xh3 + dst_off) = make_uint2(*reinterpret_cast<uint32_t*>(&ho0), *reinterpret_cast<uint32_t*>(&ho1));
  }
}

// Fused 4-stage KU=2 cp.async MoE EXL3 UP (hoisted activation ptrs, PDL overlap, RB=1 fast path)
template <int BPW, int RB>
__global__ void __launch_bounds__(256, 4) k_moe_exl3_up(Exl3MoeWeights w, int D, int I, Exl3MoeWs ws) {
  constexpr int STAGES = 4;
  constexpr int kK2 = exl3_k2(BPW);
  constexpr int kPackedU16 = 8 * kK2;
  constexpr int kPackedU32 = 4 * kK2;
  constexpr int kTileInt4 = kK2;

  const int slot = blockIdx.y;
  if (slot >= *ws.nslots) return;
  const int e = ws.slot_e[slot];
  const int cnt = ws.slot_cnt[slot];
  const int nb8 = blockIdx.x;

  union Smem {
    struct {
      uint32_t tr1[8][STAGES][2][kPackedU32];
      uint32_t tr3[8][STAGES][2][kPackedU32];
    } tr;
    struct {
      float g[RB][128];
      float u[RB][128];
    } out;
  };
  __shared__ __align__(128) Smem sm;

  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;

  const int n_tiles = I >> 4, k_pairs = D >> 5;
  const size_t mat_u16 = (size_t)(D >> 4) * n_tiles * kPackedU16;
  const size_t row_u16 = (size_t)n_tiles * kPackedU16;
  const uint16_t* const tr1_base = w.w1 + (size_t)e * mat_u16 + (size_t)(nb8 * 8 + warp) * kPackedU16;
  const uint16_t* const tr3_base = w.w3 + (size_t)e * mat_u16 + (size_t)(nb8 * 8 + warp) * kPackedU16;

  auto issue_load = [&](int kp, int stg) {
    const size_t o0 = (size_t)(kp * 2) * row_u16;
    const size_t o1 = o0 + row_u16;
    if (lane < kTileInt4) {
      cp_async16(reinterpret_cast<uint8_t*>(sm.tr.tr1[warp][stg][0]) + lane * 16,
                 reinterpret_cast<const uint8_t*>(tr1_base + o0) + lane * 16);
      cp_async16(reinterpret_cast<uint8_t*>(sm.tr.tr3[warp][stg][0]) + lane * 16,
                 reinterpret_cast<const uint8_t*>(tr3_base + o0) + lane * 16);
      cp_async16(reinterpret_cast<uint8_t*>(sm.tr.tr1[warp][stg][1]) + lane * 16,
                 reinterpret_cast<const uint8_t*>(tr1_base + o1) + lane * 16);
      cp_async16(reinterpret_cast<uint8_t*>(sm.tr.tr3[warp][stg][1]) + lane * 16,
                 reinterpret_cast<const uint8_t*>(tr3_base + o1) + lane * 16);
    }
    cp_async_commit();
  };

#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < k_pairs) issue_load(s, s);
  }
  pdl_wait();

  const bool act0 = (RB == 1) ? (g == 0) : (g < cnt);
  const bool act1 = (RB == 16) && (g + 8 < cnt);
  const size_t slot_off = (size_t)slot * kMaxRows * D + (act0 ? (size_t)g * D : 0) + 2 * t;
  const __half* const p1_base = ws.xh1 + slot_off;
  const __half* const p3_base = ws.xh3 + slot_off;

  float g0[4] = {0, 0, 0, 0}, g1[4] = {0, 0, 0, 0};
  float u0[4] = {0, 0, 0, 0}, u1[4] = {0, 0, 0, 0};

  auto step_sub = [&](int k0, const uint32_t* t1, const uint32_t* t3) {
    uint32_t a1_0 = 0, a1_1 = 0, a1_2 = 0, a1_3 = 0;
    uint32_t a3_0 = 0, a3_1 = 0, a3_2 = 0, a3_3 = 0;
    if (act0) {
      a1_0 = __ldg(reinterpret_cast<const uint32_t*>(p1_base + k0));
      a1_2 = __ldg(reinterpret_cast<const uint32_t*>(p1_base + k0 + 8));
      a3_0 = __ldg(reinterpret_cast<const uint32_t*>(p3_base + k0));
      a3_2 = __ldg(reinterpret_cast<const uint32_t*>(p3_base + k0 + 8));
    }
    if constexpr (RB == 16) {
      if (act1) {
        const size_t d8 = (size_t)8 * D + k0;
        a1_1 = __ldg(reinterpret_cast<const uint32_t*>(p1_base + d8));
        a1_3 = __ldg(reinterpret_cast<const uint32_t*>(p1_base + d8 + 8));
        a3_1 = __ldg(reinterpret_cast<const uint32_t*>(p3_base + d8));
        a3_3 = __ldg(reinterpret_cast<const uint32_t*>(p3_base + d8 + 8));
      }
    }
    __half2 f0[2], f1[2];
    dq8_mul1<BPW>(t1, lane, f0, f1);
    mma_f16(g0, a1_0, a1_1, a1_2, a1_3, *reinterpret_cast<const uint32_t*>(&f0[0]), *reinterpret_cast<const uint32_t*>(&f0[1]));
    mma_f16(g1, a1_0, a1_1, a1_2, a1_3, *reinterpret_cast<const uint32_t*>(&f1[0]), *reinterpret_cast<const uint32_t*>(&f1[1]));
    dq8_mul1<BPW>(t3, lane, f0, f1);
    mma_f16(u0, a3_0, a3_1, a3_2, a3_3, *reinterpret_cast<const uint32_t*>(&f0[0]), *reinterpret_cast<const uint32_t*>(&f0[1]));
    mma_f16(u1, a3_0, a3_1, a3_2, a3_3, *reinterpret_cast<const uint32_t*>(&f1[0]), *reinterpret_cast<const uint32_t*>(&f1[1]));
  };

  const int main_end = k_pairs - (STAGES - 1);
  for (int kp = 0; kp < main_end; ++kp) {
    issue_load(kp + STAGES - 1, (kp + STAGES - 1) & (STAGES - 1));
    cp_async_wait<STAGES - 1>();
    __syncwarp();
    const int stg = kp & (STAGES - 1);
    step_sub(kp * 32, sm.tr.tr1[warp][stg][0], sm.tr.tr3[warp][stg][0]);
    step_sub(kp * 32 + 16, sm.tr.tr1[warp][stg][1], sm.tr.tr3[warp][stg][1]);
  }
  for (int kp = max(0, main_end); kp < k_pairs; ++kp) {
    const int rem = k_pairs - 1 - kp;
    if (rem == 2) cp_async_wait<2>();
    else if (rem == 1) cp_async_wait<1>();
    else cp_async_wait<0>();
    __syncwarp();
    const int stg = kp & (STAGES - 1);
    step_sub(kp * 32, sm.tr.tr1[warp][stg][0], sm.tr.tr3[warp][stg][0]);
    step_sub(kp * 32 + 16, sm.tr.tr1[warp][stg][1], sm.tr.tr3[warp][stg][1]);
  }

  __syncthreads();
  const int c_base = warp * 16;
  const int r_lim = (RB == 1) ? 1 : cnt;
  if constexpr (RB == 1) {
    if (g == 0) {
      sm.out.g[0][c_base + 2 * t] = g0[0]; sm.out.g[0][c_base + 2 * t + 1] = g0[1];
      sm.out.g[0][c_base + 8 + 2 * t] = g1[0]; sm.out.g[0][c_base + 8 + 2 * t + 1] = g1[1];
      sm.out.u[0][c_base + 2 * t] = u0[0]; sm.out.u[0][c_base + 2 * t + 1] = u0[1];
      sm.out.u[0][c_base + 8 + 2 * t] = u1[0]; sm.out.u[0][c_base + 8 + 2 * t + 1] = u1[1];
    }
  } else {
    if (g < cnt) {
      sm.out.g[g][c_base + 2 * t] = g0[0]; sm.out.g[g][c_base + 2 * t + 1] = g0[1];
      sm.out.g[g][c_base + 8 + 2 * t] = g1[0]; sm.out.g[g][c_base + 8 + 2 * t + 1] = g1[1];
      sm.out.u[g][c_base + 2 * t] = u0[0]; sm.out.u[g][c_base + 2 * t + 1] = u0[1];
      sm.out.u[g][c_base + 8 + 2 * t] = u1[0]; sm.out.u[g][c_base + 8 + 2 * t + 1] = u1[1];
    }
    if constexpr (RB == 16) {
      if (g + 8 < cnt) {
        sm.out.g[g + 8][c_base + 2 * t] = g0[2]; sm.out.g[g + 8][c_base + 2 * t + 1] = g0[3];
        sm.out.g[g + 8][c_base + 8 + 2 * t] = g1[2]; sm.out.g[g + 8][c_base + 8 + 2 * t + 1] = g1[3];
        sm.out.u[g + 8][c_base + 2 * t] = u0[2]; sm.out.u[g + 8][c_base + 2 * t + 1] = u0[3];
        sm.out.u[g + 8][c_base + 8 + 2 * t] = u1[2]; sm.out.u[g + 8][c_base + 8 + 2 * t + 1] = u1[3];
      }
    }
  }
  __syncthreads();
  pdl_launch_dependents();

  if (warp >= r_lim) return;
  const int n0 = nb8 * 128;
  const size_t soff = (size_t)e * I + n0 + lane * 4;
  auto unpack4 = [](uint2 v, float f[4]) {
    const __half2 h0 = *reinterpret_cast<const __half2*>(&v.x);
    const __half2 h1 = *reinterpret_cast<const __half2*>(&v.y);
    f[0] = __half2float(__low2half(h0)); f[1] = __half2float(__high2half(h0));
    f[2] = __half2float(__low2half(h1)); f[3] = __half2float(__high2half(h1));
  };
  float sf1[4], sf3[4], s2[4];
  unpack4(__ldg(reinterpret_cast<const uint2*>(w.svh1 + soff)), sf1);
  unpack4(__ldg(reinterpret_cast<const uint2*>(w.svh3 + soff)), sf3);
  unpack4(__ldg(reinterpret_cast<const uint2*>(w.suh2 + soff)), s2);

  for (int r = warp; r < r_lim; r += 8) {
    const float4 fg = *reinterpret_cast<const float4*>(&sm.out.g[r][lane * 4]);
    const float4 fu = *reinterpret_cast<const float4*>(&sm.out.u[r][lane * 4]);
    float gv0 = fg.x, gv1 = fg.y, gv2 = fg.z, gv3 = fg.w;
    float uv0 = fu.x, uv1 = fu.y, uv2 = fu.z, uv3 = fu.w;
    had128_warp(gv0, gv1, gv2, gv3, lane);
    had128_warp(uv0, uv1, uv2, uv3, lane);
    const float rw = ws.slot_wts[slot * kMaxRows + r];
    float h0 = rw * silu_f(gv0 * sf1[0]) * (uv0 * sf3[0]) * s2[0];
    float h1 = rw * silu_f(gv1 * sf1[1]) * (uv1 * sf3[1]) * s2[1];
    float h2 = rw * silu_f(gv2 * sf1[2]) * (uv2 * sf3[2]) * s2[2];
    float h3 = rw * silu_f(gv3 * sf1[3]) * (uv3 * sf3[3]) * s2[3];
    had128_warp(h0, h1, h2, h3, lane);
    __half2 ho0 = __floats2half2_rn(h0, h1), ho1 = __floats2half2_rn(h2, h3);
    const size_t dst_off = ((size_t)slot * kMaxRows + r) * I + n0 + lane * 4;
    *reinterpret_cast<uint2*>(ws.hh + dst_off) =
        make_uint2(*reinterpret_cast<uint32_t*>(&ho0), *reinterpret_cast<uint32_t*>(&ho1));
  }
}

// 4-stage KU=2 cp.async MoE EXL3 DOWN (hoisted activation ptr, PDL overlap, RB=1 fast path)
template <int BPW, int RB>
__global__ void __launch_bounds__(256, 4) k_moe_exl3_down(Exl3MoeWeights w, int D, int I, Exl3MoeWs ws) {
  constexpr int STAGES = 4;
  constexpr int kK2 = exl3_k2(BPW);
  constexpr int kPackedU16 = 8 * kK2;
  constexpr int kPackedU32 = 4 * kK2;
  constexpr int kTileInt4 = kK2;

  const int slot = blockIdx.y;
  if (slot >= *ws.nslots) return;
  const int e = ws.slot_e[slot];
  const int cnt = ws.slot_cnt[slot];
  const int nb8 = blockIdx.x;

  union Smem {
    uint32_t tr[8][STAGES][2][kPackedU32];
    float out[RB][128];
  };
  __shared__ __align__(128) Smem sm;

  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;

  const int n_tiles = D >> 4, k_pairs = I >> 5;
  const size_t mat_u16 = (size_t)(I >> 4) * n_tiles * kPackedU16;
  const size_t row_u16 = (size_t)n_tiles * kPackedU16;
  const uint16_t* const tr_base = w.w2 + (size_t)e * mat_u16 + (size_t)(nb8 * 8 + warp) * kPackedU16;

  auto issue_load = [&](int kp, int stg) {
    const size_t o0 = (size_t)(kp * 2) * row_u16;
    const size_t o1 = o0 + row_u16;
    if (lane < kTileInt4) {
      cp_async16(reinterpret_cast<uint8_t*>(sm.tr[warp][stg][0]) + lane * 16,
                 reinterpret_cast<const uint8_t*>(tr_base + o0) + lane * 16);
      cp_async16(reinterpret_cast<uint8_t*>(sm.tr[warp][stg][1]) + lane * 16,
                 reinterpret_cast<const uint8_t*>(tr_base + o1) + lane * 16);
    }
    cp_async_commit();
  };

#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < k_pairs) issue_load(s, s);
  }
  pdl_wait();

  const bool act0 = (RB == 1) ? (g == 0) : (g < cnt);
  const bool act1 = (RB == 16) && (g + 8 < cnt);
  const __half* const hh_base = ws.hh + (size_t)slot * kMaxRows * I + (act0 ? (size_t)g * I : 0) + 2 * t;

  float acc0[4] = {0, 0, 0, 0}, acc1[4] = {0, 0, 0, 0};

  auto step_sub = [&](int k0, const uint32_t* t2) {
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    if (act0) {
      a0 = __ldg(reinterpret_cast<const uint32_t*>(hh_base + k0));
      a2 = __ldg(reinterpret_cast<const uint32_t*>(hh_base + k0 + 8));
    }
    if constexpr (RB == 16) {
      if (act1) {
        const size_t d8 = (size_t)8 * I + k0;
        a1 = __ldg(reinterpret_cast<const uint32_t*>(hh_base + d8));
        a3 = __ldg(reinterpret_cast<const uint32_t*>(hh_base + d8 + 8));
      }
    }
    __half2 f0[2], f1[2];
    dq8_mul1<BPW>(t2, lane, f0, f1);
    mma_f16(acc0, a0, a1, a2, a3, *reinterpret_cast<const uint32_t*>(&f0[0]), *reinterpret_cast<const uint32_t*>(&f0[1]));
    mma_f16(acc1, a0, a1, a2, a3, *reinterpret_cast<const uint32_t*>(&f1[0]), *reinterpret_cast<const uint32_t*>(&f1[1]));
  };

  const int main_end = k_pairs - (STAGES - 1);
  for (int kp = 0; kp < main_end; ++kp) {
    issue_load(kp + STAGES - 1, (kp + STAGES - 1) & (STAGES - 1));
    cp_async_wait<STAGES - 1>();
    __syncwarp();
    const int stg = kp & (STAGES - 1);
    step_sub(kp * 32, sm.tr[warp][stg][0]);
    step_sub(kp * 32 + 16, sm.tr[warp][stg][1]);
  }
  for (int kp = max(0, main_end); kp < k_pairs; ++kp) {
    const int rem = k_pairs - 1 - kp;
    if (rem == 2) cp_async_wait<2>();
    else if (rem == 1) cp_async_wait<1>();
    else cp_async_wait<0>();
    __syncwarp();
    const int stg = kp & (STAGES - 1);
    step_sub(kp * 32, sm.tr[warp][stg][0]);
    step_sub(kp * 32 + 16, sm.tr[warp][stg][1]);
  }

  __syncthreads();
  const int c_base = warp * 16;
  const int r_lim = (RB == 1) ? 1 : cnt;
  if constexpr (RB == 1) {
    if (g == 0) {
      sm.out[0][c_base + 2 * t] = acc0[0]; sm.out[0][c_base + 2 * t + 1] = acc0[1];
      sm.out[0][c_base + 8 + 2 * t] = acc1[0]; sm.out[0][c_base + 8 + 2 * t + 1] = acc1[1];
    }
  } else {
    if (g < cnt) {
      sm.out[g][c_base + 2 * t] = acc0[0]; sm.out[g][c_base + 2 * t + 1] = acc0[1];
      sm.out[g][c_base + 8 + 2 * t] = acc1[0]; sm.out[g][c_base + 8 + 2 * t + 1] = acc1[1];
    }
    if constexpr (RB == 16) {
      if (g + 8 < cnt) {
        sm.out[g + 8][c_base + 2 * t] = acc0[2]; sm.out[g + 8][c_base + 2 * t + 1] = acc0[3];
        sm.out[g + 8][c_base + 8 + 2 * t] = acc1[2]; sm.out[g + 8][c_base + 8 + 2 * t + 1] = acc1[3];
      }
    }
  }
  __syncthreads();

  if (warp >= r_lim) return;
  const int n0 = nb8 * 128;
  const uint2 sv = __ldg(reinterpret_cast<const uint2*>(w.svh2 + (size_t)e * D + n0 + lane * 4));
  const __half2 s0 = *reinterpret_cast<const __half2*>(&sv.x);
  const __half2 s1 = *reinterpret_cast<const __half2*>(&sv.y);
  const float sf0 = __half2float(__low2half(s0)), sf1 = __half2float(__high2half(s0));
  const float sf2 = __half2float(__low2half(s1)), sf3 = __half2float(__high2half(s1));

  for (int r = warp; r < r_lim; r += 8) {
    const float4 fv = *reinterpret_cast<const float4*>(&sm.out[r][lane * 4]);
    float v0 = fv.x, v1 = fv.y, v2 = fv.z, v3 = fv.w;
    had128_warp(v0, v1, v2, v3, lane);
    const size_t dst_off = ((size_t)slot * kMaxRows + r) * D + n0 + lane * 4;
    *reinterpret_cast<float4*>(ws.dout + dst_off) = make_float4(v0 * sf0, v1 * sf1, v2 * sf2, v3 * sf3);
  }
}

__global__ void k_moe_exl3_combine(int M, int D, Exl3MoeWs ws, float* __restrict__ y) {
  const int m = blockIdx.y;
  const int c4 = blockIdx.x * blockDim.x + threadIdx.x;
  if (m >= M || c4 * 4 >= D) return;
  float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
  for (int k = 0; k < kTopK; ++k) {
    const int s = ws.row_slots[m * kTopK + k];
    if (s < 0) continue;
    const int p = ws.row_pos[m * kTopK + k];
    const float4 v = *reinterpret_cast<const float4*>(ws.dout + ((size_t)s * kMaxRows + p) * D + c4 * 4);
    sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w;
  }
  *reinterpret_cast<float4*>(y + (size_t)m * D + c4 * 4) = sum;
}

// =============================================================================================
// 5. Prefill EXL3 GEMM (M >= 1):
//    - sm_110a (Thor): FUSED in-SMEM EXL3 trellis dequant -> tcgen05.mma.cta_group::1.kind::f16!
//      Zero reconstructed FP16 weight writes/reads in DRAM; dq8_mul1 writes SWIZZLE_128B B_smem
//      directly with zero shuffles and zero SMEM bank conflicts, overlapped with async tcgen05.mma.
//    - non-sm_110a: slab reconstruct + fallback FP16 GEMM + output Hadamard.
#ifdef DSGB10_SM110
__device__ __forceinline__ uint32_t exl3_smem_addr(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ uint64_t exl3_desc_swz128(uint32_t smem_addr) {
  uint64_t d = 0;
  d |= (uint64_t)((smem_addr >> 4) & 0x3FFFu);
  d |= (uint64_t)(1u) << 16;
  d |= (uint64_t)(1024u >> 4) << 32;
  d |= (uint64_t)(1u) << 46;
  d |= (uint64_t)(2u) << 61;
  return d;
}

template <int BPW, int BN, int STAGES, int GROUP_N>
__global__ void __launch_bounds__(256) k_gemm_exl3_tc5(const __half* __restrict__ A,
                                                       const uint16_t* __restrict__ trellis,
                                                       int M, int N, int K,
                                                       const __half* __restrict__ svh,
                                                       float* __restrict__ yf, __nv_bfloat16* __restrict__ yb,
                                                       int ld_out) {
  static_assert(BN == 128 || BN == 256, "BN must be 128 or 256 (multiple of 128-pt Hadamard)");
  static_assert(STAGES == 3, "3-stage cp.async + tcgen05 ring");
  constexpr int BM = 128;
  constexpr int SA = 8 * BM * 16;                  // 16 KiB
  constexpr int SB = 8 * BN * 16;                  // 16 KiB (BN=128) or 32 KiB (BN=256)
  constexpr int kNHalves = BN / 128;               // 1 or 2
  constexpr int kN16 = BN / 16;                    // 8 or 16
  constexpr int kK2 = exl3_k2(BPW);
  constexpr int kPackedU16 = 8 * kK2;
  constexpr int kPackedU32 = 4 * kK2;
  constexpr int kSubInt4 = kN16 * kK2;             // int4 loads per ks (8*kK2 or 16*kK2)
  constexpr int kTrStrideB = kN16 * kPackedU32 * 4;
  constexpr int STr = 4 * kTrStrideB;              // 512*kK2 (BN=128) or 1024*kK2 (BN=256)
  constexpr int STG = (SA + SB + STr + 1023) & ~1023;  // 1024B-aligned for SWIZZLE_128B
  constexpr uint32_t kTmemCols = BN;
  constexpr int A_IT = 1024 / 256;                 // 4

  extern __shared__ __align__(1024) uint8_t smem[];
  __shared__ uint32_t tmem_base;
  __shared__ uint64_t mbar[STAGES];

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;
  const int ks_ld = tid >> 6, sub_t = tid & 63;
  const int KT = K / 64, n_tiles = N >> 4;
  const int nt = N / BN, mt = (M + BM - 1) / BM;

  // Serpentine 2D L2-swizzled CTA order: keeps GROUP_N B-tiles pinned in Thor's 32 MiB L2 across M-tiles!
  const int lin = blockIdx.x;
  const int grp_sz = mt * GROUP_N;
  const int grp = lin / grp_sz;
  const int first_n = grp * GROUP_N;
  const int gn = min(GROUP_N, nt - first_n);
  const int in_grp = lin - grp * grp_sz;
  const int m_raw = in_grp / gn;
  const int bn = first_n + (in_grp % gn);
  const int bm = (grp & 1) ? (mt - 1 - m_raw) : m_raw;
  const int m0 = bm * BM, n0 = bn * BN;

  if (tid < STAGES) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(exl3_smem_addr(&mbar[tid])) : "memory");
  if (tid < 32) asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;\n"
                             ::"r"(exl3_smem_addr(&tmem_base)), "r"(kTmemCols) : "memory");
  __syncthreads();
  const uint32_t tD = tmem_base;

  const uint8_t* asrc[A_IT];
  uint32_t adst[A_IT];
  bool aok[A_IT];
#pragma unroll
  for (int j = 0; j < A_IT; ++j) {
    const int i = tid + j * 256, r = i >> 3, c = i & 7;
    const int row = m0 + r;
    aok[j] = row < M;
    asrc[j] = reinterpret_cast<const uint8_t*>(A + (size_t)(aok[j] ? row : 0) * K + 8 * c);
    adst[j] = r * 128 + (c ^ (r & 7)) * 16;
  }

  const uint16_t* const tr_col0 = trellis + (size_t)(n0 >> 4) * kPackedU16;
  const size_t row_u16 = (size_t)n_tiles * kPackedU16;
  const uint32_t s_base = exl3_smem_addr(smem);

  auto load_stg = [&](int kt, int buf) {
    const uint32_t s0 = s_base + buf * STG;
#pragma unroll
    for (int j = 0; j < A_IT; ++j)
      asm volatile("{\n .reg .pred p; setp.ne.u32 p, %2, 0;\n"
                   " @p cp.async.cg.shared.global [%0], [%1], 16;\n"
                   " @!p st.shared.v4.u32 [%0], {0,0,0,0};\n}\n"
                   ::"r"(s0 + adst[j]), "l"(asrc[j] + (size_t)kt * 128), "r"((int)aok[j]) : "memory");
    const uint8_t* src = reinterpret_cast<const uint8_t*>(tr_col0 + (size_t)(kt * 4 + ks_ld) * row_u16);
    const uint32_t dst = s0 + SA + SB + ks_ld * kTrStrideB;
#pragma unroll
    for (int u = sub_t; u < kSubInt4; u += 64)
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst + u * 16), "l"(src + u * 16) : "memory");
    cp_async_commit();
  };

  // Decode packed trellis in sTr[buf] directly into SWIZZLE_128B sB[buf] (zero shuffles, zero bank conflicts!)
  auto decode_b = [&](int buf) {
    uint8_t* const sB_ptr = smem + buf * STG + SA;
    const uint32_t* const tr_ptr = reinterpret_cast<const uint32_t*>(sB_ptr + SB);
#pragma unroll
    for (int nh = 0; nh < kNHalves; ++nh) {
      const int n0_r = nh * 128 + warp * 16 + g;
      const int n1_r = n0_r + 8;
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const uint32_t* tp = tr_ptr + (ks * kN16 + nh * 8 + warp) * kPackedU32;
        __half2 f0[2], f1[2];
        dq8_mul1<BPW>(tp, lane, f0, f1);
        const uint32_t c0 = ((2 * ks) ^ g) * 16 + t * 4;
        const uint32_t c1 = ((2 * ks + 1) ^ g) * 16 + t * 4;
        *reinterpret_cast<uint32_t*>(sB_ptr + n0_r * 128 + c0) = *reinterpret_cast<const uint32_t*>(&f0[0]);
        *reinterpret_cast<uint32_t*>(sB_ptr + n0_r * 128 + c1) = *reinterpret_cast<const uint32_t*>(&f0[1]);
        *reinterpret_cast<uint32_t*>(sB_ptr + n1_r * 128 + c0) = *reinterpret_cast<const uint32_t*>(&f1[0]);
        *reinterpret_cast<uint32_t*>(sB_ptr + n1_r * 128 + c1) = *reinterpret_cast<const uint32_t*>(&f1[1]);
      }
    }
  };

  // FP16 x FP16 -> FP32 tcgen05 descriptor: dtype_D=1 (f32, bit 4), dtype_A=0 (f16), dtype_B=0 (f16)
  constexpr uint32_t kIdesc = (1u << 4) | (((uint32_t)BN >> 3) << 17) | (8u << 24);

  if (KT > 0) load_stg(0, 0);
  if (KT > 1) load_stg(1, 1);
  if (KT > 0) {
    if (KT > 1) cp_async_wait<1>();
    else cp_async_wait<0>();
    __syncthreads();
    decode_b(0);
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();
  }

  for (int kt = 0; kt < KT; ++kt) {
    const int b = kt % STAGES;
    if (tid == 0) {
      const uint32_t sA_b = s_base + b * STG;
      const uint32_t sB_b = sA_b + SA;
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const uint32_t acc = (kt > 0 || ks > 0) ? 1u : 0u;
        asm volatile("{ .reg .pred p; setp.ne.u32 p, %4, 0;\n"
                     "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p; }\n"
                     ::"r"(tD), "l"(exl3_desc_swz128(sA_b + ks * 32)), "l"(exl3_desc_swz128(sB_b + ks * 32)),
                       "r"(kIdesc), "r"(acc) : "memory");
      }
      asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n"
                   ::"r"(exl3_smem_addr(&mbar[b])) : "memory");
    }

    const int nk = kt + 2;
    if (nk < KT) {
      const int nb = nk % STAGES;
      if (nk >= STAGES) {
        if (tid == 0) {
          const uint32_t par = ((nk - STAGES) / STAGES) & 1u;
          asm volatile("{\n .reg .pred p;\n W:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W;\n}\n"
                       ::"r"(exl3_smem_addr(&mbar[nb])), "r"(par) : "memory");
        }
        __syncthreads();
      }
      load_stg(nk, nb);
    }

    if (kt + 1 < KT) {
      if (kt + 2 < KT) cp_async_wait<1>();
      else cp_async_wait<0>();
      __syncthreads();
      decode_b((kt + 1) % STAGES);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      __syncthreads();
    }
  }

  if (KT > 0) {
    if (tid == 0) {
      const uint32_t par = ((KT - 1) / STAGES) & 1u;
      asm volatile("{\n .reg .pred p;\n W:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W;\n}\n"
                   ::"r"(exl3_smem_addr(&mbar[(KT - 1) % STAGES])), "r"(par) : "memory");
    }
    __syncthreads();
  }

  // Epilogue: warps 0..3 (tid < 128) read TMEM into XOR-swizzled s_out[128][BN], then 128-pt Hadamard + svh!
  float* s_out = reinterpret_cast<float*>(smem);
  if (tid < 128) {
    const int sw = tid & 7;
#pragma unroll
    for (int c0 = 0; c0 < BN; c0 += 8) {
      float v[8];
      asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
                   : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]),
                     "=f"(v[4]), "=f"(v[5]), "=f"(v[6]), "=f"(v[7])
                   : "r"(tD + c0));
      asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
      const int c4_0 = ((c0 >> 2) ^ sw) << 2;
      const int c4_1 = (((c0 >> 2) + 1) ^ sw) << 2;
      *reinterpret_cast<float4*>(&s_out[tid * BN + c4_0]) = make_float4(v[0], v[1], v[2], v[3]);
      *reinterpret_cast<float4*>(&s_out[tid * BN + c4_1]) = make_float4(v[4], v[5], v[6], v[7]);
    }
  }
  __syncthreads();

#pragma unroll
  for (int hb = 0; hb < BN / 128; ++hb) {
    const int col_base = hb * 128;
    uint2 sv = {0, 0};
    if (svh) sv = __ldg(reinterpret_cast<const uint2*>(svh + n0 + col_base + lane * 4));
    const __half2 s0 = *reinterpret_cast<const __half2*>(&sv.x);
    const __half2 s1 = *reinterpret_cast<const __half2*>(&sv.y);
    const float sf0 = svh ? __half2float(__low2half(s0)) : 1.f;
    const float sf1 = svh ? __half2float(__high2half(s0)) : 1.f;
    const float sf2 = svh ? __half2float(__low2half(s1)) : 1.f;
    const float sf3 = svh ? __half2float(__high2half(s1)) : 1.f;

    for (int r = warp; r < 128; r += 8) {
      const int row = m0 + r;
      if (row >= M) break;
      const int c4 = (((col_base >> 2) + lane) ^ (r & 7)) << 2;
      const float4 fv = *reinterpret_cast<const float4*>(&s_out[r * BN + c4]);
      float v0 = fv.x, v1 = fv.y, v2 = fv.z, v3 = fv.w;
      had128_warp(v0, v1, v2, v3, lane);
      v0 *= sf0; v1 *= sf1; v2 *= sf2; v3 *= sf3;
      const size_t off = (size_t)row * ld_out + n0 + col_base + lane * 4;
      if (yf) *reinterpret_cast<float4*>(yf + off) = make_float4(v0, v1, v2, v3);
      if (yb) {
        uint2 out;
        out.x = pack_bf16x2(v0, v1);
        out.y = pack_bf16x2(v2, v3);
        *reinterpret_cast<uint2*>(yb + off) = out;
      }
    }
  }

  __syncthreads();
  if (tid < 32) asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;\n" ::"r"(tmem_base), "r"(kTmemCols) : "memory");
}

template <int BN, int STAGES, int GROUP_N>
__global__ void __launch_bounds__(256) k_gemm_f16_tc5(const __half* __restrict__ A, const __half* __restrict__ B_nk,
                                                      int M, int N, int K,
                                                      const __half* __restrict__ svh,
                                                      float* __restrict__ yf, __nv_bfloat16* __restrict__ yb,
                                                      int n_out_off, int ld_out) {
  static_assert(BN == 128 || BN == 256, "BN must be 128 or 256 (multiple of 128-pt Hadamard)");
  constexpr int BM = 128;
  constexpr int SA = 8 * BM * 16;  // 16 KiB
  constexpr int SB = 8 * BN * 16;  // 16 KiB (BN=128) or 32 KiB (BN=256)
  constexpr int STG = SA + SB;
  constexpr uint32_t kTmemCols = BN;
  constexpr int A_IT = 1024 / 256;      // 4
  constexpr int B_IT = (BN * 8) / 256;  // 4 (BN=128) or 8 (BN=256)

  extern __shared__ __align__(1024) uint8_t smem[];
  __shared__ uint32_t tmem_base;
  __shared__ uint64_t mbar[STAGES];

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int KT = K / 64;
  const int nt = N / BN, mt = (M + BM - 1) / BM;

  const int lin = blockIdx.x;
  const int grp_sz = mt * GROUP_N;
  const int grp = lin / grp_sz;
  const int first_n = grp * GROUP_N;
  const int gn = min(GROUP_N, nt - first_n);
  const int in_grp = lin - grp * grp_sz;
  const int m_raw = in_grp / gn;
  const int bn = first_n + (in_grp % gn);
  const int bm = (grp & 1) ? (mt - 1 - m_raw) : m_raw;
  const int m0 = bm * BM, n0 = bn * BN;

  if (tid < STAGES) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(exl3_smem_addr(&mbar[tid])) : "memory");
  if (tid < 32) asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;\n"
                             ::"r"(exl3_smem_addr(&tmem_base)), "r"(kTmemCols) : "memory");
  __syncthreads();
  const uint32_t tD = tmem_base;

  const uint8_t* asrc[A_IT];
  uint32_t adst[A_IT];
  bool aok[A_IT];
#pragma unroll
  for (int j = 0; j < A_IT; ++j) {
    const int i = tid + j * 256, r = i >> 3, c = i & 7;
    const int row = m0 + r;
    aok[j] = row < M;
    asrc[j] = reinterpret_cast<const uint8_t*>(A + (size_t)(aok[j] ? row : 0) * K + 8 * c);
    adst[j] = r * 128 + (c ^ (r & 7)) * 16;
  }

  const uint8_t* bsrc[B_IT];
  uint32_t bdst[B_IT];
#pragma unroll
  for (int j = 0; j < B_IT; ++j) {
    const int i = tid + j * 256, r = i >> 3, c = i & 7;
    bsrc[j] = reinterpret_cast<const uint8_t*>(B_nk + (size_t)(n0 + r) * K + 8 * c);
    bdst[j] = SA + r * 128 + (c ^ (r & 7)) * 16;
  }

  const uint32_t s_base = exl3_smem_addr(smem);
  auto load_stg = [&](int kt, int buf) {
    const uint32_t s0 = s_base + buf * STG;
#pragma unroll
    for (int j = 0; j < A_IT; ++j)
      asm volatile("{\n .reg .pred p; setp.ne.u32 p, %2, 0;\n"
                   " @p cp.async.cg.shared.global [%0], [%1], 16;\n"
                   " @!p st.shared.v4.u32 [%0], {0,0,0,0};\n}\n"
                   ::"r"(s0 + adst[j]), "l"(asrc[j] + (size_t)kt * 128), "r"((int)aok[j]) : "memory");
#pragma unroll
    for (int j = 0; j < B_IT; ++j)
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                   ::"r"(s0 + bdst[j]), "l"(bsrc[j] + (size_t)kt * 128) : "memory");
    cp_async_commit();
  };

  constexpr uint32_t kIdesc = (1u << 4) | (((uint32_t)BN >> 3) << 17) | (8u << 24);

  pdl_wait();

#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < KT) load_stg(s, s);
  }

  for (int kt = 0; kt < KT; ++kt) {
    const int b = kt % STAGES;
    const int rem = KT - 1 - kt;
    if (rem >= STAGES - 1) cp_async_wait<STAGES - 2>();
    else if (rem == 2) cp_async_wait<2>();
    else if (rem == 1) cp_async_wait<1>();
    else cp_async_wait<0>();
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();

    if (tid == 0) {
      const uint32_t sA_b = s_base + b * STG;
      const uint32_t sB_b = sA_b + SA;
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const uint32_t acc = (kt > 0 || ks > 0) ? 1u : 0u;
        asm volatile("{ .reg .pred p; setp.ne.u32 p, %4, 0;\n"
                     "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p; }\n"
                     ::"r"(tD), "l"(exl3_desc_swz128(sA_b + ks * 32)), "l"(exl3_desc_swz128(sB_b + ks * 32)),
                       "r"(kIdesc), "r"(acc) : "memory");
      }
      asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n"
                   ::"r"(exl3_smem_addr(&mbar[b])) : "memory");
    }

    const int nk = kt + STAGES - 1;
    if (nk < KT) {
      const int nb = nk % STAGES;
      if (nk >= STAGES) {
        if (tid == 0) {
          const uint32_t par = ((nk - STAGES) / STAGES) & 1u;
          asm volatile("{\n .reg .pred p;\n W:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W;\n}\n"
                       ::"r"(exl3_smem_addr(&mbar[nb])), "r"(par) : "memory");
        }
        __syncthreads();
      }
      load_stg(nk, nb);
    }
  }

  if (KT > 0) {
    if (tid == 0) {
      const uint32_t par = ((KT - 1) / STAGES) & 1u;
      asm volatile("{\n .reg .pred p;\n W:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W;\n}\n"
                   ::"r"(exl3_smem_addr(&mbar[(KT - 1) % STAGES])), "r"(par) : "memory");
    }
    __syncthreads();
  }

  float* s_out = reinterpret_cast<float*>(smem);
  if (tid < 128) {
    const int sw = tid & 7;
#pragma unroll
    for (int c0 = 0; c0 < BN; c0 += 8) {
      float v[8];
      asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
                   : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]),
                     "=f"(v[4]), "=f"(v[5]), "=f"(v[6]), "=f"(v[7])
                   : "r"(tD + c0));
      asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
      const int c4_0 = ((c0 >> 2) ^ sw) << 2;
      const int c4_1 = (((c0 >> 2) + 1) ^ sw) << 2;
      *reinterpret_cast<float4*>(&s_out[tid * BN + c4_0]) = make_float4(v[0], v[1], v[2], v[3]);
      *reinterpret_cast<float4*>(&s_out[tid * BN + c4_1]) = make_float4(v[4], v[5], v[6], v[7]);
    }
  }
  __syncthreads();

#pragma unroll
  for (int hb = 0; hb < BN / 128; ++hb) {
    const int col_base = hb * 128;
    uint2 sv = {0, 0};
    if (svh) sv = __ldg(reinterpret_cast<const uint2*>(svh + n_out_off + n0 + col_base + lane * 4));
    const __half2 s0 = *reinterpret_cast<const __half2*>(&sv.x);
    const __half2 s1 = *reinterpret_cast<const __half2*>(&sv.y);
    const float sf0 = svh ? __half2float(__low2half(s0)) : 1.f;
    const float sf1 = svh ? __half2float(__high2half(s0)) : 1.f;
    const float sf2 = svh ? __half2float(__low2half(s1)) : 1.f;
    const float sf3 = svh ? __half2float(__high2half(s1)) : 1.f;

    for (int r = warp; r < 128; r += 8) {
      const int row = m0 + r;
      if (row >= M) break;
      const int c4 = (((col_base >> 2) + lane) ^ (r & 7)) << 2;
      const float4 fv = *reinterpret_cast<const float4*>(&s_out[r * BN + c4]);
      float v0 = fv.x, v1 = fv.y, v2 = fv.z, v3 = fv.w;
      had128_warp(v0, v1, v2, v3, lane);
      v0 *= sf0; v1 *= sf1; v2 *= sf2; v3 *= sf3;
      const size_t off = (size_t)row * ld_out + n_out_off + n0 + col_base + lane * 4;
      if (yf) *reinterpret_cast<float4*>(yf + off) = make_float4(v0, v1, v2, v3);
      if (yb) {
        uint2 out;
        out.x = pack_bf16x2(v0, v1);
        out.y = pack_bf16x2(v2, v3);
        *reinterpret_cast<uint2*>(yb + off) = out;
      }
    }
  }

  __syncthreads();
  if (tid < 32) asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;\n" ::"r"(tmem_base), "r"(kTmemCols) : "memory");
}

void dispatch_gemm_f16_tc5(const __half* xh, const __half* w_nk, int M, int nc, int K,
                           const __half* svh, float* yf, __nv_bfloat16* yb, int n0, int ldy, cudaStream_t st) {
  const int mt = (M + 127) / 128;
  // BN=256, STAGES=4 (192 KiB SMEM, 1 CTA/SM, halves A reads) when nc % 256 == 0 and >= 20 CTAs;
  // else BN=128, STAGES=3 (96 KiB SMEM, 2 CTAs/SM).
  if (nc % 256 == 0 && (nc / 256) * mt >= 20) {
    constexpr size_t kSmem = 4u * (16384u + 32768u);  // 192 KiB
    static bool attr = false;
    if (!attr) {
      CUDA_CHECK(cudaFuncSetAttribute(k_gemm_f16_tc5<256, 4, 4>,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kSmem));
      attr = true;
    }
    k_gemm_f16_tc5<256, 4, 4><<<dim3((nc / 256) * mt), dim3(256), kSmem, st>>>(
        xh, w_nk, M, nc, K, svh, yf, yb, n0, ldy);
  } else {
    constexpr size_t kSmem = 3u * (16384u + 16384u);  // 96 KiB
    static bool attr = false;
    if (!attr) {
      CUDA_CHECK(cudaFuncSetAttribute(k_gemm_f16_tc5<128, 3, 8>,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kSmem));
      attr = true;
    }
    k_gemm_f16_tc5<128, 3, 8><<<dim3((nc / 128) * mt), dim3(256), kSmem, st>>>(
        xh, w_nk, M, nc, K, svh, yf, yb, n0, ldy);
  }
}

template <int BPW>
void dispatch_gemm_exl3_tc5(const __half* xh, const uint16_t* trellis, int M, int N, int K,
                            const __half* svh, float* yf, __nv_bfloat16* yb, int ldy, cudaStream_t st) {
  const int mt = (M + 127) / 128;
  // Use BN=256 when N is a multiple of 256 and grid >= 20 CTAs (cuts A reads in half; saturates all 20 SMs!)
  if (N % 256 == 0 && (N / 256) * mt >= 20) {
    constexpr size_t kStg = (16384 + 32768 + 1024 * exl3_k2(BPW) + 1023) & ~size_t(1023);
    constexpr size_t kSmem = (size_t)3 * kStg;
    static bool attr = false;
    if (!attr) {
      CUDA_CHECK(cudaFuncSetAttribute(k_gemm_exl3_tc5<BPW, 256, 3, 4>,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kSmem));
      attr = true;
    }
    k_gemm_exl3_tc5<BPW, 256, 3, 4><<<dim3((N / 256) * mt), dim3(256), kSmem, st>>>(
        xh, trellis, M, N, K, svh, yf, yb, ldy);
  } else {
    constexpr size_t kStg = (16384 + 16384 + 512 * exl3_k2(BPW) + 1023) & ~size_t(1023);
    constexpr size_t kSmem = (size_t)3 * kStg;
    static bool attr = false;
    if (!attr) {
      CUDA_CHECK(cudaFuncSetAttribute(k_gemm_exl3_tc5<BPW, 128, 3, 8>,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kSmem));
      attr = true;
    }
    k_gemm_exl3_tc5<BPW, 128, 3, 8><<<dim3((N / 128) * mt), dim3(256), kSmem, st>>>(
        xh, trellis, M, N, K, svh, yf, yb, ldy);
  }
}
#else
// Portable fallback FP16 GEMM (used on non-sm_110a targets)
__global__ void k_gemm_f16_naive(const __half* __restrict__ A, const __half* __restrict__ B_nk,
                                 int M, int N, int K, float* __restrict__ yh, int n_out_off, int ld_out) {
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= M || col >= N) return;
  float sum = 0.f;
  for (int k = 0; k < K; ++k) sum += __half2float(A[(size_t)row * K + k]) * __half2float(B_nk[(size_t)col * K + k]);
  yh[(size_t)row * ld_out + n_out_off + col] = sum;
}
#endif

// =============================================================================================
// 6. Fused Routed EXL3 MoE Prefill (register-direct mma.sync.m16n8k16 + ldmatrix.x4):
// - 4 CTAs/SM occupancy, ZERO decoded-weight SMEM, ZERO tcgen05 proxy fence stalls!
// - Splits expert tiles into 3 tiers: 33..64 rows (MR=4), 17..32 rows (MR=2), 1..16 rows (MR=1)!
// - Supports phased execution + column-group DOWN [col0, col0+cols) overlapped with combine_rs!
constexpr int kExl3PfTileRows = 64;

__device__ __forceinline__ uint32_t exl3_pf_smem_addr(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void exl3_ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                                 uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

struct Exl3MoePfWs {
  int* cnt;             // [E]
  int* off;             // [E]
  int* cursor;          // [E]
  int* n64;             // [1] count of tiles with 33..64 rows (MR=4)
  int* n32;             // [1] count of tiles with 17..32 rows (MR=2)
  int* n16;             // [1] count of tiles with 1..16 rows  (MR=1)
  int4* tiles64;        // [maxt64]  {expert, base, rows, total_cnt}
  int4* tiles32;        // [E+1]     {expert, base, rows, total_cnt}
  int4* tiles16;        // [E+1]     {expert, base, rows, total_cnt}
  int* perm_tok;        // [P]
  int* perm_exp;        // [P]
  float* perm_w;        // [P]
  int* pos_of;          // [P]
  int* pos_srt;         // [M * kTopK] sorted by expert id
  __half* gate;         // [P * I] post-Hadamard*svh1 gate output
  __half* hh;           // [P * I] pre-Hadamard intermediate ready for w2
  __nv_bfloat16* dout;  // [P * D] per-pick down output (aliased as __half* xh during up!)
  size_t bytes;
};

Exl3MoePfWs carve_moe_exl3_pf(void* base, int M, int E, int D, int I) {
  auto* p = static_cast<uint8_t*>(base);
  size_t off = 0;
  auto alloc = [&](size_t n) -> void* {
    off = (off + 255) & ~size_t(255);
    void* r = p ? p + off : nullptr;
    off += n;
    return r;
  };
  const size_t P = (size_t)M * kTopK;
  const size_t maxt64 = (size_t)E + P / 33 + 1;
  const size_t maxt_sm = (size_t)E + 1;
  Exl3MoePfWs w{};
  w.cnt = (int*)alloc((size_t)E * sizeof(int));
  w.off = (int*)alloc((size_t)E * sizeof(int));
  w.cursor = (int*)alloc((size_t)E * sizeof(int));
  w.n64 = (int*)alloc(sizeof(int));
  w.n32 = (int*)alloc(sizeof(int));
  w.n16 = (int*)alloc(sizeof(int));
  w.tiles64 = (int4*)alloc(maxt64 * sizeof(int4));
  w.tiles32 = (int4*)alloc(maxt_sm * sizeof(int4));
  w.tiles16 = (int4*)alloc(maxt_sm * sizeof(int4));
  w.perm_tok = (int*)alloc(P * sizeof(int));
  w.perm_exp = (int*)alloc(P * sizeof(int));
  w.perm_w = (float*)alloc(P * sizeof(float));
  w.pos_of = (int*)alloc(P * sizeof(int));
  w.pos_srt = (int*)alloc(P * sizeof(int));
  w.gate = (__half*)alloc(P * (size_t)I * sizeof(__half));
  w.hh = (__half*)alloc(P * (size_t)I * sizeof(__half));
  w.dout = (__nv_bfloat16*)alloc(P * (size_t)D * sizeof(__nv_bfloat16));
  w.bytes = (off + 255) & ~size_t(255);
  return w;
}

__global__ void k_moe_exl3_pf_bucket(const int* __restrict__ idx, int P, int E, Exl3MoePfWs ws) {
  __shared__ int scnt[1024];
  const int tid = threadIdx.x;
  if (tid < E) scnt[tid] = 0;
  __syncthreads();
  for (int i = tid; i < P; i += blockDim.x) atomicAdd(&scnt[idx[i]], 1);
  __syncthreads();
  if (tid == 0) {
    int sum = 0, n64 = 0, n32 = 0, n16 = 0;
    for (int e = 0; e < E; ++e) {
      const int c = scnt[e];
      ws.cnt[e] = c;
      ws.off[e] = sum;
      ws.cursor[e] = sum;
      for (int p0 = 0; p0 < c; p0 += kExl3PfTileRows) {
        const int r = min(kExl3PfTileRows, c - p0);
        const int4 t = make_int4(e, sum + p0, r, c);
        if (r > 32) ws.tiles64[n64++] = t;
        else if (r > 16) ws.tiles32[n32++] = t;
        else ws.tiles16[n16++] = t;
      }
      sum += c;
    }
    *ws.n64 = n64;
    *ws.n32 = n32;
    *ws.n16 = n16;
  }
}

__global__ void k_moe_exl3_pf_scatter(const int* __restrict__ idx, const float* __restrict__ wts, int P, Exl3MoePfWs ws) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= P) return;
  const int e = idx[i];
  const int pos = atomicAdd(&ws.cursor[e], 1);
  ws.perm_tok[pos] = i / kTopK;
  ws.perm_exp[pos] = e;
  ws.perm_w[pos] = wts[i];
  ws.pos_of[i] = pos;
}

__global__ void k_moe_exl3_pf_sortpos(const int* __restrict__ idx, int M, Exl3MoePfWs ws) {
  const int m = blockIdx.x * blockDim.x + threadIdx.x;
  if (m >= M) return;
  int ex[kTopK], pos[kTopK];
#pragma unroll
  for (int k = 0; k < kTopK; ++k) ex[k] = idx[m * kTopK + k], pos[k] = ws.pos_of[m * kTopK + k];
#pragma unroll
  for (int i = 1; i < kTopK; ++i)
#pragma unroll
    for (int j = i; j > 0; --j)
      if (ex[j] < ex[j - 1]) {
        int te = ex[j]; ex[j] = ex[j - 1]; ex[j - 1] = te;
        int tp = pos[j]; pos[j] = pos[j - 1]; pos[j - 1] = tp;
      }
#pragma unroll
  for (int k = 0; k < kTopK; ++k) ws.pos_srt[m * kTopK + k] = pos[k];
}

// Coalesced per-pick pre-Hadamard: x[perm_tok[p]] * suh[perm_exp[p]] -> had128 -> xh[p] (fp16)
__global__ void __launch_bounds__(256) k_moe_exl3_pf_pre_had(
    const __nv_bfloat16* __restrict__ x, const __half* __restrict__ suh,
    const int* __restrict__ perm_tok, const int* __restrict__ perm_exp,
    __half* __restrict__ xh, int P, int D) {
  const int p = blockIdx.y;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int blk = blockIdx.x * 8 + warp;
  if (p >= P || blk * 128 >= D) return;
  const int tok = perm_tok[p];
  const int e = perm_exp[p];
  const size_t xoff = (size_t)tok * D + (size_t)blk * 128 + lane * 4;
  const size_t soff = (size_t)e * D + (size_t)blk * 128 + lane * 4;
  const size_t ooff = (size_t)p * D + (size_t)blk * 128 + lane * 4;
  const uint2 xv = __ldg(reinterpret_cast<const uint2*>(x + xoff));
  const uint2 sv = __ldg(reinterpret_cast<const uint2*>(suh + soff));
  const __nv_bfloat162 xb0 = *reinterpret_cast<const __nv_bfloat162*>(&xv.x);
  const __nv_bfloat162 xb1 = *reinterpret_cast<const __nv_bfloat162*>(&xv.y);
  const __half2 sh0 = *reinterpret_cast<const __half2*>(&sv.x);
  const __half2 sh1 = *reinterpret_cast<const __half2*>(&sv.y);
  float v0 = __bfloat162float(__low2bfloat16(xb0)) * __half2float(__low2half(sh0));
  float v1 = __bfloat162float(__high2bfloat16(xb0)) * __half2float(__high2half(sh0));
  float v2 = __bfloat162float(__low2bfloat16(xb1)) * __half2float(__low2half(sh1));
  float v3 = __bfloat162float(__high2bfloat16(xb1)) * __half2float(__high2half(sh1));
  had128_warp(v0, v1, v2, v3, lane);
  __half2 o0 = __floats2half2_rn(v0, v1), o1 = __floats2half2_rn(v2, v3);
  *reinterpret_cast<uint2*>(xh + ooff) = make_uint2(*reinterpret_cast<uint32_t*>(&o0), *reinterpret_cast<uint32_t*>(&o1));
}

// Epilogue modes for the unified EXL3 MoE tile GEMMs:
//   0: W1   -> had128 * svh1 -> fp16 ws.gate[P, I]
//   1: W3   -> had128 * svh3, fused rw * silu(ws.gate) * up * suh2 -> had128 -> fp16 ws.hh[P, I]
//   2: DOWN -> had128 * svh2 -> bf16 ws.dout[P, D] (columns [cb_start*128, (cb_start+ncb_sub)*128))
// Register-direct mma.sync.m16n8k16 + ldmatrix.x4 EXL3 MoE tile GEMM:
// 4 CTAs/SM occupancy, ZERO decoded-weight SMEM, ZERO tcgen05 proxy fence stalls!
template <int BPW, int MR, int MODE>
__global__ void __launch_bounds__(256, (MR == 4 ? 3 : 4)) k_moe_exl3_pf_gemm_mmas(
    const uint16_t* __restrict__ W, const __half* __restrict__ X,
    const __half* __restrict__ svh, const __half* __restrict__ suh2,
    const int* __restrict__ ntiles_ptr, const int4* __restrict__ tiles_ptr,
    int N, int K, int cb_start, int ncb_sub, int gcb, Exl3MoePfWs ws) {
  static_assert(MR == 1 || MR == 2 || MR == 4, "MR must be 1, 2, or 4");
  constexpr int STAGES = 3;
  constexpr int kK2 = exl3_k2(BPW);
  constexpr int kPackedU16 = 8 * kK2;
  constexpr int kPackedU32 = 4 * kK2;
  constexpr int kSubInt4 = 8 * kK2;
  constexpr int kSTr = 4 * 8 * kPackedU32;
  constexpr int kM = MR * 16;                 // 16 (MR=1), 32 (MR=2), or 64 (MR=4)
  constexpr int kSX = kM * 128;               // 2 KiB, 4 KiB, or 8 KiB
  constexpr int kXChunks = kM * 8;            // 128, 256, or 512 int4 chunks
  constexpr int X_IT = (kXChunks + 255) / 256;  // 1 (MR=1,2) or 2 (MR=4)

  union Smem {
    struct {
      uint8_t x[STAGES][kSX];
      uint32_t tr[STAGES][kSTr];
    } p;
    float out[kM][128];
  };
  __shared__ __align__(128) Smem sm;

  const int tile = blockIdx.y;
  if (tile >= *ntiles_ptr) return;
  const int4 te = tiles_ptr[tile];
  const int e = te.x, base = te.y, rows = te.z;
  const int cb0 = cb_start + blockIdx.x * gcb;
  const int nb = min(gcb, cb_start + ncb_sub - cb0);
  if (nb <= 0) return;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int n_tiles = N >> 4, k_tiles = K >> 4, KT = K / 64;
  const size_t mat_u16 = (size_t)k_tiles * n_tiles * kPackedU16;
  const size_t row_u16 = (size_t)n_tiles * kPackedU16;
  const int ks_ld = tid >> 6, sub_t = tid & 63;

  const uint8_t* xsrc[X_IT];
  uint32_t xdst[X_IT];
  bool xok[X_IT];
  bool xvalid[X_IT];
#pragma unroll
  for (int j = 0; j < X_IT; ++j) {
    const int i = tid + j * 256, r = i >> 3, c = i & 7;
    xvalid[j] = i < kXChunks;
    xok[j] = xvalid[j] && (r < rows);
    xsrc[j] = reinterpret_cast<const uint8_t*>(X + (size_t)(base + (xok[j] ? r : 0)) * K + c * 8);
    xdst[j] = xvalid[j] ? (r * 128 + (c ^ (r & 7)) * 16) : 0u;
  }
  const uint32_t sx_base = exl3_pf_smem_addr(sm.p.x);
  const uint32_t str_base = exl3_pf_smem_addr(sm.p.tr);
  const int ldm_r = lane & 15, ldm_c0 = lane >> 4;

  for (int bi = 0; bi < nb; ++bi) {
    const int ng = cb0 + bi;
    const uint16_t* const tr_base = W + (size_t)e * mat_u16 + (size_t)ng * 8 * kPackedU16;

    auto issue = [&](int kt, int stg) {
      const uint32_t sx0 = sx_base + stg * kSX;
#pragma unroll
      for (int j = 0; j < X_IT; ++j) {
        if (xvalid[j])
          asm volatile("{\n .reg .pred p; setp.ne.u32 p, %2, 0;\n"
                       " @p cp.async.cg.shared.global [%0], [%1], 16;\n"
                       " @!p st.shared.v4.u32 [%0], {0,0,0,0};\n}\n"
                       ::"r"(sx0 + xdst[j]), "l"(xsrc[j] + (size_t)kt * 128), "r"((int)xok[j]) : "memory");
      }
      const uint8_t* src = reinterpret_cast<const uint8_t*>(tr_base + (size_t)(kt * 4 + ks_ld) * row_u16);
      const uint32_t dst = str_base + stg * (kSTr * 4) + ks_ld * (8 * kPackedU32 * 4);
#pragma unroll
      for (int u = sub_t; u < kSubInt4; u += 64)
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst + u * 16), "l"(src + u * 16) : "memory");
      cp_async_commit();
    };

    float acc0[MR][4] = {};
    float acc1[MR][4] = {};

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
      if (s < KT) issue(s, s);
    }

    for (int kt = 0; kt < KT; ++kt) {
      const int stg = kt % STAGES;
      const int nkt = kt + STAGES - 1;
      const int rem = KT - 1 - kt;
      if (rem >= STAGES - 1) cp_async_wait<STAGES - 2>();
      else if (rem == 1) cp_async_wait<1>();
      else cp_async_wait<0>();
      __syncthreads();
      if (nkt < KT) issue(nkt, nkt % STAGES);

      const uint32_t sx_stg = sx_base + stg * kSX;
      __half2 f0[2], f1[2];
      dq8_mul1<BPW>(sm.p.tr[stg] + warp * kPackedU32, lane, f0, f1);
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const uint32_t b00 = *reinterpret_cast<const uint32_t*>(&f0[0]);
        const uint32_t b01 = *reinterpret_cast<const uint32_t*>(&f0[1]);
        const uint32_t b10 = *reinterpret_cast<const uint32_t*>(&f1[0]);
        const uint32_t b11 = *reinterpret_cast<const uint32_t*>(&f1[1]);
        constexpr int kSplit = (MR == 4) ? 2 : MR;
#pragma unroll
        for (int mr = 0; mr < kSplit; ++mr) {
          const int r = mr * 16 + ldm_r;
          const int c = (ks * 2 + ldm_c0) ^ (r & 7);
          uint32_t a0, a1, a2, a3;
          exl3_ldmatrix_x4(a0, a1, a2, a3, sx_stg + r * 128 + c * 16);
          mma_f16(acc0[mr], a0, a1, a2, a3, b00, b01);
          mma_f16(acc1[mr], a0, a1, a2, a3, b10, b11);
        }
        if (ks < 3) dq8_mul1<BPW>(sm.p.tr[stg] + ((ks + 1) * 8 + warp) * kPackedU32, lane, f0, f1);
#pragma unroll
        for (int mr = kSplit; mr < MR; ++mr) {
          const int r = mr * 16 + ldm_r;
          const int c = (ks * 2 + ldm_c0) ^ (r & 7);
          uint32_t a0, a1, a2, a3;
          exl3_ldmatrix_x4(a0, a1, a2, a3, sx_stg + r * 128 + c * 16);
          mma_f16(acc0[mr], a0, a1, a2, a3, b00, b01);
          mma_f16(acc1[mr], a0, a1, a2, a3, b10, b11);
        }
      }
    }
    __syncthreads();  // Done with sm.p before reusing union as sm.out

    const int c_base = warp * 16;
#pragma unroll
    for (int mr = 0; mr < MR; ++mr) {
      const int r0 = mr * 16 + g, r1 = r0 + 8;
      if (r0 < rows) {
        sm.out[r0][c_base + 2 * t] = acc0[mr][0];
        sm.out[r0][c_base + 2 * t + 1] = acc0[mr][1];
        sm.out[r0][c_base + 8 + 2 * t] = acc1[mr][0];
        sm.out[r0][c_base + 8 + 2 * t + 1] = acc1[mr][1];
      }
      if (r1 < rows) {
        sm.out[r1][c_base + 2 * t] = acc0[mr][2];
        sm.out[r1][c_base + 2 * t + 1] = acc0[mr][3];
        sm.out[r1][c_base + 8 + 2 * t] = acc1[mr][2];
        sm.out[r1][c_base + 8 + 2 * t + 1] = acc1[mr][3];
      }
    }
    __syncthreads();

    const int n0 = ng * 128;
    const size_t soff = (size_t)e * N + n0 + lane * 4;
    const uint2 sv = __ldg(reinterpret_cast<const uint2*>(svh + soff));
    const __half2 s0 = *reinterpret_cast<const __half2*>(&sv.x), s1 = *reinterpret_cast<const __half2*>(&sv.y);
    const float sf0 = __half2float(__low2half(s0)), sf1 = __half2float(__high2half(s0));
    const float sf2 = __half2float(__low2half(s1)), sf3 = __half2float(__high2half(s1));

    float s2_0 = 1.f, s2_1 = 1.f, s2_2 = 1.f, s2_3 = 1.f;
    if constexpr (MODE == 1) {
      const uint2 su2 = __ldg(reinterpret_cast<const uint2*>(suh2 + soff));
      const __half2 u0 = *reinterpret_cast<const __half2*>(&su2.x), u1 = *reinterpret_cast<const __half2*>(&su2.y);
      s2_0 = __half2float(__low2half(u0)); s2_1 = __half2float(__high2half(u0));
      s2_2 = __half2float(__low2half(u1)); s2_3 = __half2float(__high2half(u1));
    }

    for (int r = warp; r < rows; r += 8) {
      const float4 fv = *reinterpret_cast<const float4*>(&sm.out[r][lane * 4]);
      float v0 = fv.x, v1 = fv.y, v2 = fv.z, v3 = fv.w;
      had128_warp(v0, v1, v2, v3, lane);
      v0 *= sf0; v1 *= sf1; v2 *= sf2; v3 *= sf3;
      const size_t ooff = (size_t)(base + r) * N + n0 + lane * 4;
      if constexpr (MODE == 0) {
        __half2 ho0 = __floats2half2_rn(v0, v1), ho1 = __floats2half2_rn(v2, v3);
        *reinterpret_cast<uint2*>(ws.gate + ooff) =
            make_uint2(*reinterpret_cast<uint32_t*>(&ho0), *reinterpret_cast<uint32_t*>(&ho1));
      } else if constexpr (MODE == 1) {
        const uint2 gv = __ldg(reinterpret_cast<const uint2*>(ws.gate + ooff));
        const __half2 g0 = *reinterpret_cast<const __half2*>(&gv.x), g1 = *reinterpret_cast<const __half2*>(&gv.y);
        const float rw = ws.perm_w[base + r];
        float h0 = rw * silu_f(__half2float(__low2half(g0))) * v0 * s2_0;
        float h1 = rw * silu_f(__half2float(__high2half(g0))) * v1 * s2_1;
        float h2 = rw * silu_f(__half2float(__low2half(g1))) * v2 * s2_2;
        float h3 = rw * silu_f(__half2float(__high2half(g1))) * v3 * s2_3;
        had128_warp(h0, h1, h2, h3, lane);
        __half2 ho0 = __floats2half2_rn(h0, h1), ho1 = __floats2half2_rn(h2, h3);
        *reinterpret_cast<uint2*>(ws.hh + ooff) =
            make_uint2(*reinterpret_cast<uint32_t*>(&ho0), *reinterpret_cast<uint32_t*>(&ho1));
      } else {
        uint2 out;
        out.x = pack_bf16x2(v0, v1);
        out.y = pack_bf16x2(v2, v3);
        *reinterpret_cast<uint2*>(ws.dout + ooff) = out;
      }
    }
    __syncthreads();
  }
}

__global__ void k_moe_exl3_pf_combine(int M, int D, Exl3MoePfWs ws, float* __restrict__ y) {
  const int m = blockIdx.y;
  const int c8 = blockIdx.x * blockDim.x + threadIdx.x;
  if (m >= M || c8 * 8 >= D) return;
  float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
  float s4 = 0.f, s5 = 0.f, s6 = 0.f, s7 = 0.f;
#pragma unroll
  for (int k = 0; k < kTopK; ++k) {
    const int pos = ws.pos_srt[m * kTopK + k];
    const uint4 v = __ldg(reinterpret_cast<const uint4*>(ws.dout + (size_t)pos * D + c8 * 8));
    s0 += bf16_lo(v.x); s1 += bf16_hi(v.x);
    s2 += bf16_lo(v.y); s3 += bf16_hi(v.y);
    s4 += bf16_lo(v.z); s5 += bf16_hi(v.z);
    s6 += bf16_lo(v.w); s7 += bf16_hi(v.w);
  }
  *reinterpret_cast<float4*>(y + (size_t)m * D + c8 * 8) = make_float4(s0, s1, s2, s3);
  *reinterpret_cast<float4*>(y + (size_t)m * D + c8 * 8 + 4) = make_float4(s4, s5, s6, s7);
}

// =============================================================================================
// 7. Utility kernels for EXL3 model integration

// Apply H_128 along N (row of length N) and multiply by svh[N], writing transposed [N, K] fp32
__global__ void __launch_bounds__(256) k_exl3_had_svh_transpose(const __half* __restrict__ w_kn,
                                                                const __half* __restrict__ svh,
                                                                float* __restrict__ w_nk, int K, int N) {
  const int k = blockIdx.y;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int blk = blockIdx.x * 8 + warp;
  if (k >= K || blk * 128 >= N) return;
  const int n0 = blk * 128 + lane * 4;
  const uint2 wv = __ldg(reinterpret_cast<const uint2*>(w_kn + (size_t)k * N + n0));
  const __half2 h0 = *reinterpret_cast<const __half2*>(&wv.x);
  const __half2 h1 = *reinterpret_cast<const __half2*>(&wv.y);
  float v0 = __half2float(__low2half(h0)), v1 = __half2float(__high2half(h0));
  float v2 = __half2float(__low2half(h1)), v3 = __half2float(__high2half(h1));
  had128_warp(v0, v1, v2, v3, lane);
  if (svh) {
    const uint2 sv = __ldg(reinterpret_cast<const uint2*>(svh + n0));
    const __half2 s0 = *reinterpret_cast<const __half2*>(&sv.x);
    const __half2 s1 = *reinterpret_cast<const __half2*>(&sv.y);
    v0 *= __half2float(__low2half(s0));
    v1 *= __half2float(__high2half(s0));
    v2 *= __half2float(__low2half(s1));
    v3 *= __half2float(__high2half(s1));
  }
  w_nk[(size_t)(n0 + 0) * K + k] = v0;
  w_nk[(size_t)(n0 + 1) * K + k] = v1;
  w_nk[(size_t)(n0 + 2) * K + k] = v2;
  w_nk[(size_t)(n0 + 3) * K + k] = v3;
}

// Apply H_128 along K (row of length K) and multiply by suh[K], writing BF16 [N, K]
__global__ void __launch_bounds__(256) k_exl3_had_suh_bf16(const float* __restrict__ w_nk,
                                                           const __half* __restrict__ suh,
                                                           __nv_bfloat16* __restrict__ out, int N, int K) {
  const int n = blockIdx.y;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int blk = blockIdx.x * 8 + warp;
  if (n >= N || blk * 128 >= K) return;
  const int k0 = blk * 128 + lane * 4;
  const size_t off = (size_t)n * K + k0;
  const float4 fv = *reinterpret_cast<const float4*>(w_nk + off);
  float v0 = fv.x, v1 = fv.y, v2 = fv.z, v3 = fv.w;
  had128_warp(v0, v1, v2, v3, lane);
  if (suh) {
    const uint2 sv = __ldg(reinterpret_cast<const uint2*>(suh + k0));
    const __half2 s0 = *reinterpret_cast<const __half2*>(&sv.x);
    const __half2 s1 = *reinterpret_cast<const __half2*>(&sv.y);
    v0 *= __half2float(__low2half(s0));
    v1 *= __half2float(__high2half(s0));
    v2 *= __half2float(__low2half(s1));
    v3 *= __half2float(__high2half(s1));
  }
  uint2 o;
  o.x = pack_bf16x2(v0, v1);
  o.y = pack_bf16x2(v2, v3);
  *reinterpret_cast<uint2*>(out + off) = o;
}

// FP8 e4m3 [M, K] + ue8m0 [M, K/32] -> BF16 [M, K]
__global__ void __launch_bounds__(256) k_fp8_to_bf16(const uint8_t* __restrict__ xq,
                                                     const uint8_t* __restrict__ xs,
                                                     int M, int K, __nv_bfloat16* __restrict__ out) {
  const size_t total = (size_t)M * K;
  const size_t idx4 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t base = idx4 * 4;
  if (base >= total) return;
  const int m = (int)(base / K);
  const int k = (int)(base % K);
  const uint32_t q4 = *reinterpret_cast<const uint32_t*>(xq + base);
  const uint32_t e = xs[(size_t)m * (K / 32) + (k / 32)];
  const float s = e ? __uint_as_float(e << 23) : 0x1p-127f;
  const float v0 = __half2float(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)(q4 & 0xffu), __NV_E4M3))) * s;
  const float v1 = __half2float(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)((q4 >> 8) & 0xffu), __NV_E4M3))) * s;
  const float v2 = __half2float(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)((q4 >> 16) & 0xffu), __NV_E4M3))) * s;
  const float v3 = __half2float(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)((q4 >> 24) & 0xffu), __NV_E4M3))) * s;
  uint2 o;
  o.x = pack_bf16x2(v0, v1);
  o.y = pack_bf16x2(v2, v3);
  *reinterpret_cast<uint2*>(out + base) = o;
}

__global__ void __launch_bounds__(256) k_swiglu_bf16(const __nv_bfloat16* __restrict__ g,
                                                     const __nv_bfloat16* __restrict__ u,
                                                     __nv_bfloat16* __restrict__ out, size_t n) {
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const float gv = __bfloat162float(g[i]);
    const float uv = __bfloat162float(u[i]);
    out[i] = __float2bfloat16_rn(silu_f(gv) * uv);
  }
}

__global__ void __launch_bounds__(256) k_add_f32_inplace(float* __restrict__ dst, const float* __restrict__ src, size_t n) {
  if ((n & 3) == 0) {
    const size_t n4 = n >> 2;
    float4* d4 = reinterpret_cast<float4*>(dst);
    const float4* s4 = reinterpret_cast<const float4*>(src);
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t)gridDim.x * blockDim.x) {
      float4 a = d4[i], b = s4[i];
      d4[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    }
    return;
  }
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    dst[i] += src[i];
}

__global__ void __launch_bounds__(256) k_f16_to_bf16(const __half* __restrict__ in, __nv_bfloat16* __restrict__ out, size_t n) {
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    out[i] = __float2bfloat16_rn(__half2float(in[i]));
}

__global__ void __launch_bounds__(256) k_f16_to_f32(const __half* __restrict__ in, float* __restrict__ out, size_t n) {
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    out[i] = __half2float(in[i]);
}

// Quantize row-major F16 [N][K] -> row-major E4M3 [N][K] + UE8M0 scales [N/32][K/32] (32x32 blocks).
// Exact 0-error round-trip for weights originally quantized to 32x32 FP8 (e.g. 1214 engram.wkv).
__global__ void __launch_bounds__(256) k_f16_to_fp8_block32(const __half* __restrict__ in, uint8_t* __restrict__ q,
                                                            uint8_t* __restrict__ s, int N, int K) {
  __shared__ float sm[8];
  const int bn = blockIdx.y, bk = blockIdx.x;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int r = tid >> 3, c0 = (tid & 7) << 2;
  const size_t off = (size_t)(bn * 32 + r) * K + bk * 32 + c0;
  const uint2 hv = *reinterpret_cast<const uint2*>(in + off);
  const __half2 h0 = *reinterpret_cast<const __half2*>(&hv.x);
  const __half2 h1 = *reinterpret_cast<const __half2*>(&hv.y);
  const float v0 = __half2float(__low2half(h0)), v1 = __half2float(__high2half(h0));
  const float v2 = __half2float(__low2half(h1)), v3 = __half2float(__high2half(h1));
  float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
  amax = warp_max(amax);
  if (lane == 0) sm[warp] = amax;
  __syncthreads();
  if (warp == 0) {
    float m = lane < 8 ? sm[lane] : 0.f;
    m = warp_max(m);
    if (lane == 0) sm[0] = m;
  }
  __syncthreads();
  const float bmax = sm[0];
  uint32_t e = 127u;
  if (bmax > 0.f) {
    const uint32_t b = __float_as_uint(bmax * (1.0f / 448.0f));
    e = ((b >> 23) & 0xFFu) + ((b & 0x7FFFFFu) != 0);
    if (e < 1u) e = 1u;
    if (e > 254u) e = 254u;
  }
  const uint32_t q4 = quant_e4m3(v0, e) | (quant_e4m3(v1, e) << 8) |
                      (quant_e4m3(v2, e) << 16) | (quant_e4m3(v3, e) << 24);
  *reinterpret_cast<uint32_t*>(q + off) = q4;
  if (tid == 0) s[(size_t)bn * (K / 32) + bk] = (uint8_t)e;
}

__global__ void __launch_bounds__(256) k_mul_f32(const float* __restrict__ a, const float* __restrict__ b,
                                                 float* __restrict__ out, size_t n) {
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    out[i] = __fmul_rn(a[i], b[i]);
}

// Lazily allocated internal scratch for convenience wrappers when caller passes ws=nullptr
struct Exl3Scratch {
  void* ptr = nullptr;
  size_t cap = 0;
  void* get(size_t need) {
    if (need > cap) {
      if (ptr) cudaFree(ptr);
      CUDA_CHECK(cudaMalloc(&ptr, need));
      cap = need;
    }
    return ptr;
  }
};
Exl3Scratch& tls_scratch() {
  static thread_local Exl3Scratch s;
  return s;
}

}  // namespace

void exl3_had128(const __nv_bfloat16* x, const __half* suh, __half* xh, int M, int K, cudaStream_t st, int ld_x) {
  if (K % 128) { fprintf(stderr, "exl3_had128: K=%d not multiple of 128\n", K); abort(); }
  const int ldx = ld_x ? ld_x : K;
  k_had128_bf16_to_f16<<<dim3((K / 128 + 7) / 8, M), 256, 0, st>>>(x, suh, xh, M, K, ldx);
  CUDA_CHECK(cudaGetLastError());
}

void exl3_reconstruct(const uint16_t* trellis, __half* out, int K, int N, int bpw, bool transpose_nk, cudaStream_t st) {
  if (K % 16 || N % 128) { fprintf(stderr, "exl3_reconstruct: K=%d N=%d\n", K, N); abort(); }
  if (transpose_nk) launch_reconstruct_impl<true>(trellis, out, K, N, 0, N / 16, bpw, st);
  else launch_reconstruct_impl<false>(trellis, out, K, N, 0, N / 16, bpw, st);
}

void exl3_dequant_bf16(const uint16_t* trellis, const __half* suh, const __half* svh,
                       int N, int K, int bpw, __nv_bfloat16* out, cudaStream_t st) {
  if (K % 128 || N % 128) { fprintf(stderr, "exl3_dequant_bf16: N=%d K=%d\n", N, K); abort(); }
  __half* tmp_kn = nullptr;
  float* tmp_nk = nullptr;
  CUDA_CHECK(cudaMalloc(&tmp_kn, (size_t)K * N * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&tmp_nk, (size_t)N * K * sizeof(float)));
  exl3_reconstruct(trellis, tmp_kn, K, N, bpw, false, st);
  k_exl3_had_svh_transpose<<<dim3((N / 128 + 7) / 8, K), 256, 0, st>>>(tmp_kn, svh, tmp_nk, K, N);
  k_exl3_had_suh_bf16<<<dim3((K / 128 + 7) / 8, N), 256, 0, st>>>(tmp_nk, suh, out, N, K);
  CUDA_CHECK(cudaStreamSynchronize(st));
  CUDA_CHECK(cudaFree(tmp_kn));
  CUDA_CHECK(cudaFree(tmp_nk));
}

void fp8_to_bf16(const uint8_t* xq, const uint8_t* xs, int M, int K, __nv_bfloat16* out, cudaStream_t st) {
  if (K % 32) { fprintf(stderr, "fp8_to_bf16: K=%d\n", K); abort(); }
  const size_t n4 = (size_t)M * K / 4;
  if (!n4) return;
  k_fp8_to_bf16<<<(unsigned)((n4 + 255) / 256), 256, 0, st>>>(xq, xs, M, K, out);
  CUDA_CHECK(cudaGetLastError());
}

void swiglu_bf16(const __nv_bfloat16* gate_up1, const __nv_bfloat16* up3, __nv_bfloat16* out, size_t n, cudaStream_t st) {
  if (!n) return;
  const unsigned blocks = (unsigned)std::min<size_t>((n + 255) / 256, 4096);
  k_swiglu_bf16<<<blocks, 256, 0, st>>>(gate_up1, up3, out, n);
  CUDA_CHECK(cudaGetLastError());
}

void add_f32_inplace(float* dst, const float* src, size_t n, cudaStream_t st) {
  if (!n) return;
  const unsigned blocks = (unsigned)std::min<size_t>((n + 255) / 256, 4096);
  k_add_f32_inplace<<<blocks, 256, 0, st>>>(dst, src, n);
  CUDA_CHECK(cudaGetLastError());
}

void f16_to_bf16(const __half* in, __nv_bfloat16* out, size_t n, cudaStream_t st) {
  if (!n) return;
  const unsigned blocks = (unsigned)std::min<size_t>((n + 255) / 256, 4096);
  k_f16_to_bf16<<<blocks, 256, 0, st>>>(in, out, n);
  CUDA_CHECK(cudaGetLastError());
}

void f16_to_f32(const __half* in, float* out, size_t n, cudaStream_t st) {
  if (!n) return;
  const unsigned blocks = (unsigned)std::min<size_t>((n + 255) / 256, 4096);
  k_f16_to_f32<<<blocks, 256, 0, st>>>(in, out, n);
  CUDA_CHECK(cudaGetLastError());
}

void f16_to_fp8_block32(const __half* in, uint8_t* q, uint8_t* s, int N, int K, cudaStream_t st) {
  if (N % 32 || K % 32) { fprintf(stderr, "f16_to_fp8_block32: bad shape N=%d K=%d\n", N, K); abort(); }
  k_f16_to_fp8_block32<<<dim3(K / 32, N / 32), 256, 0, st>>>(in, q, s, N, K);
  CUDA_CHECK(cudaGetLastError());
}

void exl3_init() { (void)exl3_splitk_buf(); }

void mul_f32(const float* a, const float* b, float* out, size_t n, cudaStream_t st) {
  if (!n) return;
  const unsigned blocks = (unsigned)std::min<size_t>((n + 255) / 256, 4096);
  k_mul_f32<<<blocks, 256, 0, st>>>(a, b, out, n);
  CUDA_CHECK(cudaGetLastError());
}

void gemv_exl3_xh(const __half* xh, int M, const uint16_t* trellis, const __half* svh,
                  int N, int K, int bpw, float* yf, __nv_bfloat16* yb, cudaStream_t st, int ld_y, bool add_to_y) {
  if (M < 1 || M > kMaxRows || K % 128 || N % 128) {
    fprintf(stderr, "gemv_exl3_xh: bad shape M=%d N=%d K=%d\n", M, N, K);
    abort();
  }
  const int ldy = ld_y ? ld_y : N;
  if (M == 1) dispatch_gemv_exl3<1>(xh, 1, trellis, svh, N, K, ldy, bpw, yf, yb, add_to_y, st);
  else if (M <= kLowRows) dispatch_gemv_exl3<kLowRows>(xh, M, trellis, svh, N, K, ldy, bpw, yf, yb, add_to_y, st);
  else dispatch_gemv_exl3<kMaxRows>(xh, M, trellis, svh, N, K, ldy, bpw, yf, yb, add_to_y, st);
  CUDA_CHECK(cudaGetLastError());
}

void gemv_exl3(const __nv_bfloat16* x, int M, const uint16_t* trellis, const __half* suh, const __half* svh,
               int N, int K, int bpw, float* yf, __nv_bfloat16* yb, __half* xh_scratch, cudaStream_t st,
               int ld_x, int ld_y, bool add_to_y) {
  __half* xh = xh_scratch ? xh_scratch : static_cast<__half*>(tls_scratch().get((size_t)M * K * sizeof(__half)));
  exl3_had128(x, suh, xh, M, K, st, ld_x);
  gemv_exl3_xh(xh, M, trellis, svh, N, K, bpw, yf, yb, st, ld_y, add_to_y);
}

void gemv_exl3_grouped(const Exl3GemvGroup* groups, int G, int M, int N_grp, int K, int bpw,
                       __half* xh_scratch, cudaStream_t st, int ld_x, int ld_y, bool add_to_y) {
  if (G < 1 || G > 4 || M < 1 || M > kMaxRows || K % 128 || N_grp % 128) {
    fprintf(stderr, "gemv_exl3_grouped: bad shape G=%d M=%d N_grp=%d K=%d\n", G, M, N_grp, K);
    abort();
  }
  Exl3GroupArgs args{};
  for (int g = 0; g < G; ++g) {
    args.x[g] = groups[g].x;
    args.trellis[g] = groups[g].trellis;
    args.suh[g] = groups[g].suh;
    args.svh[g] = groups[g].svh;
    args.yf[g] = groups[g].yf;
    args.yb[g] = groups[g].yb;
  }
  __half* xh = xh_scratch ? xh_scratch : static_cast<__half*>(tls_scratch().get((size_t)G * M * K * sizeof(__half)));
  const int ldx = ld_x ? ld_x : K;
  const int ldy = ld_y ? ld_y : N_grp;
  k_had128_grouped<<<dim3((K / 128 + 7) / 8, M * G), 256, 0, st>>>(args, xh, G, M, K, ldx);
  if (M == 1) dispatch_gemv_exl3_grouped<1>(args, xh, G, 1, N_grp, K, ldy, bpw, add_to_y, st);
  else if (M <= kLowRows) dispatch_gemv_exl3_grouped<kLowRows>(args, xh, G, M, N_grp, K, ldy, bpw, add_to_y, st);
  else dispatch_gemv_exl3_grouped<kMaxRows>(args, xh, G, M, N_grp, K, ldy, bpw, add_to_y, st);
  CUDA_CHECK(cudaGetLastError());
}

void gemv_exl3_pair(const __nv_bfloat16* x, int M,
                    const uint16_t* tr0, const __half* suh0, const __half* svh0, int N0, __nv_bfloat16* yb0,
                    const uint16_t* tr1, const __half* suh1, const __half* svh1, int N1, __nv_bfloat16* yb1,
                    int K, int bpw, __half* xh_scratch, cudaStream_t st) {
  if (M < 1 || M > kMaxRows || K % 128 || N0 % 128 || N1 % 128) {
    fprintf(stderr, "gemv_exl3_pair: bad shape M=%d N0=%d N1=%d K=%d\n", M, N0, N1, K);
    abort();
  }
  __half* xh = xh_scratch ? xh_scratch : static_cast<__half*>(tls_scratch().get((size_t)2 * M * K * sizeof(__half)));
  __half* xh0 = xh;
  __half* xh1 = xh + (size_t)M * K;
  k_had128_pair<<<dim3((K / 128 + 7) / 8, M), 256, 0, st>>>(x, suh0, suh1, xh0, xh1, M, K);
  Exl3PairArgs args{{tr0, tr1}, {svh0, svh1}, {yb0, yb1}, {N0, N1}};
  if (M == 1) dispatch_gemv_exl3_pair<1>(args, xh0, xh1, 1, K, bpw, st);
  else if (M <= kLowRows) dispatch_gemv_exl3_pair<kLowRows>(args, xh0, xh1, M, K, bpw, st);
  else dispatch_gemv_exl3_pair<kMaxRows>(args, xh0, xh1, M, K, bpw, st);
  CUDA_CHECK(cudaGetLastError());
}

void gemv_exl3_shared_ffn(const __nv_bfloat16* x, int M,
                          const uint16_t* w1, const __half* suh1, const __half* svh1, int bpw1,
                          const uint16_t* w3, const __half* suh3, const __half* svh3, int bpw3,
                          const uint16_t* w2, const __half* suh2, const __half* svh2, int bpw2,
                          int D, int I, __half* xh_scratch, float* y, cudaStream_t st, bool add_to_y) {
  if (M < 1 || M > kMaxRows || D % 128 || I % 128) {
    fprintf(stderr, "gemv_exl3_shared_ffn: bad shape M=%d D=%d I=%d\n", M, D, I);
    abort();
  }
  __half* xh = xh_scratch ? xh_scratch : static_cast<__half*>(tls_scratch().get((size_t)M * (2 * D + I) * sizeof(__half)));
  __half* xh1 = xh;
  __half* xh3 = xh + (size_t)M * D;
  __half* xh_out = xh + (size_t)2 * M * D;
  if (bpw1 == bpw3) {
    k_had128_pair<<<dim3((D / 128 + 7) / 8, M), 256, 0, st>>>(x, suh1, suh3, xh1, xh3, M, D);
    if (M == 1) dispatch_gemv_exl3_swiglu<1>(xh1, xh3, 1, w1, svh1, w3, svh3, suh2, I, D, bpw1, xh_out, st);
    else if (M <= kLowRows) dispatch_gemv_exl3_swiglu<kLowRows>(xh1, xh3, M, w1, svh1, w3, svh3, suh2, I, D, bpw1, xh_out, st);
    else dispatch_gemv_exl3_swiglu<kMaxRows>(xh1, xh3, M, w1, svh1, w3, svh3, suh2, I, D, bpw1, xh_out, st);
    gemv_exl3_xh(xh_out, M, w2, svh2, D, I, bpw2, y, nullptr, st, D, add_to_y);
  } else {
    // Mixed-bpw fallback: still gets Split-K + add_to_y!
    __nv_bfloat16* u1 = reinterpret_cast<__nv_bfloat16*>(xh3);
    __nv_bfloat16* u3 = u1 + (size_t)M * I;
    gemv_exl3(x, M, w1, suh1, svh1, I, D, bpw1, nullptr, u1, xh1, st);
    gemv_exl3(x, M, w3, suh3, svh3, I, D, bpw3, nullptr, u3, xh1, st);
    swiglu_bf16(u1, u3, u1, (size_t)M * I, st);
    gemv_exl3(u1, M, w2, suh2, svh2, D, I, bpw2, y, nullptr, xh1, st, I, D, add_to_y);
  }
  CUDA_CHECK(cudaGetLastError());
}

size_t moe_exl3_workspace_bytes(int D, int I) { return carve_moe_exl3(nullptr, D, I).bytes; }

template <int BPW, int RB>
void launch_moe_exl3_body(const Exl3MoeWeights& w, int M, int D, int I, int max_slots,
                          const Exl3MoeWs& ws, cudaStream_t st) {
  (void)M;
  launch_pdl(k_moe_exl3_up<BPW, RB>, dim3(I / 128, max_slots), dim3(256), 0, st, true, w, D, I, ws);
  launch_pdl(k_moe_exl3_down<BPW, RB>, dim3(D / 128, max_slots), dim3(256), 0, st, true, w, D, I, ws);
}

void moe_exl3(const __nv_bfloat16* x, int M, const int* idx, const float* wts,
              const Exl3MoeWeights& w, int D, int I, int bpw, void* ws_buf, float* y, cudaStream_t st) {
  if (M < 1 || M > kMaxRows || D % 128 || I % 128) {
    fprintf(stderr, "moe_exl3: bad shape M=%d D=%d I=%d\n", M, D, I);
    abort();
  }
  Exl3MoeWs ws = carve_moe_exl3(ws_buf, D, I);
  const int max_slots = std::min(M * kTopK, kMaxUnion);
  k_moe_exl3_plan<<<1, 256, 0, st>>>(idx, wts, M, 0, ws);
  k_moe_exl3_pre<<<dim3((D / 128 + 7) / 8, max_slots), 256, 0, st>>>(x, w.suh1, w.suh3, D, ws);
  if (M == 1) {
    if (bpw == 2) launch_moe_exl3_body<2, 1>(w, 1, D, I, max_slots, ws, st);
    else if (bpw == 25) launch_moe_exl3_body<25, 1>(w, 1, D, I, max_slots, ws, st);
    else if (bpw == 3) launch_moe_exl3_body<3, 1>(w, 1, D, I, max_slots, ws, st);
    else if (bpw == 4) launch_moe_exl3_body<4, 1>(w, 1, D, I, max_slots, ws, st);
    else { fprintf(stderr, "moe_exl3: unsupported bpw=%d\n", bpw); abort(); }
  } else if (M <= kLowRows) {
    if (bpw == 2) launch_moe_exl3_body<2, kLowRows>(w, M, D, I, max_slots, ws, st);
    else if (bpw == 25) launch_moe_exl3_body<25, kLowRows>(w, M, D, I, max_slots, ws, st);
    else if (bpw == 3) launch_moe_exl3_body<3, kLowRows>(w, M, D, I, max_slots, ws, st);
    else if (bpw == 4) launch_moe_exl3_body<4, kLowRows>(w, M, D, I, max_slots, ws, st);
    else { fprintf(stderr, "moe_exl3: unsupported bpw=%d\n", bpw); abort(); }
  } else {
    if (bpw == 2) launch_moe_exl3_body<2, kMaxRows>(w, M, D, I, max_slots, ws, st);
    else if (bpw == 25) launch_moe_exl3_body<25, kMaxRows>(w, M, D, I, max_slots, ws, st);
    else if (bpw == 3) launch_moe_exl3_body<3, kMaxRows>(w, M, D, I, max_slots, ws, st);
    else if (bpw == 4) launch_moe_exl3_body<4, kMaxRows>(w, M, D, I, max_slots, ws, st);
    else { fprintf(stderr, "moe_exl3: unsupported bpw=%d\n", bpw); abort(); }
  }
  k_moe_exl3_combine<<<dim3((D / 4 + 63) / 64, M), 64, 0, st>>>(M, D, ws, y);
  CUDA_CHECK(cudaGetLastError());
}

size_t gemm_exl3_p_workspace_bytes(int M, int N, int K) {
  const size_t xh_bytes = (size_t)M * K * sizeof(__half);
  const int max_slab = std::max(4096, (int)((20u << 20) / (unsigned)K) & ~255);
  const int n_slab = std::min(N, max_slab);
  const size_t w_bytes = (size_t)n_slab * K * sizeof(__half);
#ifdef DSGB10_SM110
  if (M <= 128) return (xh_bytes + 255) & ~size_t(255);
  return ((xh_bytes + 255) & ~size_t(255)) + ((w_bytes + 255) & ~size_t(255));
#else
  const size_t yh_bytes = (size_t)M * N * sizeof(float);
  return ((xh_bytes + 255) & ~size_t(255)) + ((w_bytes + 255) & ~size_t(255)) + yh_bytes;
#endif
}

void gemm_exl3_p(const __nv_bfloat16* x, int M, const uint16_t* trellis, const __half* suh, const __half* svh,
                 int N, int K, int bpw, float* yf, __nv_bfloat16* yb, void* ws_buf, cudaStream_t st,
                 int ld_x, int ld_y) {
  if (M < 1 || K % 128 || N % 128) {
    fprintf(stderr, "gemm_exl3_p: bad shape M=%d N=%d K=%d\n", M, N, K);
    abort();
  }
  const size_t xh_bytes = (size_t)M * K * sizeof(__half);
  const int ldy = ld_y ? ld_y : N;
#ifdef DSGB10_SM110
  if (M <= 128) {
    // 1 M-tile: fused in-SMEM trellis dequant -> tcgen05 avoids writing/reading reconstructed FP16 weights!
    const size_t need = (xh_bytes + 255) & ~size_t(255);
    __half* xh = static_cast<__half*>(ws_buf ? ws_buf : tls_scratch().get(need));
    exl3_had128(x, suh, xh, M, K, st, ld_x);
    switch (bpw) {
      case 2: dispatch_gemm_exl3_tc5<2>(xh, trellis, M, N, K, svh, yf, yb, ldy, st); break;
      case 25: dispatch_gemm_exl3_tc5<25>(xh, trellis, M, N, K, svh, yf, yb, ldy, st); break;
      case 3: dispatch_gemm_exl3_tc5<3>(xh, trellis, M, N, K, svh, yf, yb, ldy, st); break;
      case 4: dispatch_gemm_exl3_tc5<4>(xh, trellis, M, N, K, svh, yf, yb, ldy, st); break;
      case 5: dispatch_gemm_exl3_tc5<5>(xh, trellis, M, N, K, svh, yf, yb, ldy, st); break;
      case 6: dispatch_gemm_exl3_tc5<6>(xh, trellis, M, N, K, svh, yf, yb, ldy, st); break;
      case 7: dispatch_gemm_exl3_tc5<7>(xh, trellis, M, N, K, svh, yf, yb, ldy, st); break;
      case 8: dispatch_gemm_exl3_tc5<8>(xh, trellis, M, N, K, svh, yf, yb, ldy, st); break;
      default: fprintf(stderr, "gemm_exl3_p: unsupported bpw=%d\n", bpw); abort();
    }
  } else {
    // M > 128: reconstruct FP16 weight slab ONCE + pure tcgen05 FP16 GEMM (~2x faster than re-decoding per M-tile!)
    const int max_slab = std::max(4096, (int)((20u << 20) / (unsigned)K) & ~255);
    const int n_slab = std::min(N, max_slab);
    const size_t w_bytes = (size_t)n_slab * K * sizeof(__half);
    const size_t need = ((xh_bytes + 255) & ~size_t(255)) + ((w_bytes + 255) & ~size_t(255));
    uint8_t* base = static_cast<uint8_t*>(ws_buf ? ws_buf : tls_scratch().get(need));
    __half* xh = reinterpret_cast<__half*>(base);
    __half* w_nk = reinterpret_cast<__half*>(base + ((xh_bytes + 255) & ~size_t(255)));
    exl3_had128(x, suh, xh, M, K, st, ld_x);
    for (int n0 = 0; n0 < N; n0 += n_slab) {
      const int nc = std::min(n_slab, N - n0);
      launch_reconstruct_impl<true>(trellis, w_nk, K, nc, n0 / 16, N / 16, bpw, st);
      dispatch_gemm_f16_tc5(xh, w_nk, M, nc, K, svh, yf, yb, n0, ldy, st);
    }
  }
#else
  const int max_slab = std::max(4096, (int)((20u << 20) / (unsigned)K) & ~255);
  const int n_slab = std::min(N, max_slab);
  const size_t w_bytes = (size_t)n_slab * K * sizeof(__half);
  const size_t yh_bytes = (size_t)M * N * sizeof(float);
  const size_t need = ((xh_bytes + 255) & ~size_t(255)) + ((w_bytes + 255) & ~size_t(255)) + yh_bytes;
  uint8_t* base = static_cast<uint8_t*>(ws_buf ? ws_buf : tls_scratch().get(need));
  __half* xh = reinterpret_cast<__half*>(base);
  __half* w_nk = reinterpret_cast<__half*>(base + ((xh_bytes + 255) & ~size_t(255)));
  float* yh = reinterpret_cast<float*>(base + ((xh_bytes + 255) & ~size_t(255)) + ((w_bytes + 255) & ~size_t(255)));
  exl3_had128(x, suh, xh, M, K, st, ld_x);
  for (int n0 = 0; n0 < N; n0 += n_slab) {
    const int nc = std::min(n_slab, N - n0);
    launch_reconstruct_impl<true>(trellis, w_nk, K, nc, n0 / 16, N / 16, bpw, st);
    k_gemm_f16_naive<<<dim3((nc + 15) / 16, (M + 15) / 16), dim3(16, 16), 0, st>>>(xh, w_nk, M, nc, K, yh, n0, N);
  }
  k_had128_f32_out<<<dim3(N / 128, M), 32, 0, st>>>(yh, svh, yf, yb, M, N, ldy);
#endif
  CUDA_CHECK(cudaGetLastError());
}

template <int BPW>
void launch_moe_exl3_pf_impl(const __nv_bfloat16* x, const Exl3MoeWeights& w, int P, int E, int D, int I,
                             const Exl3MoePfWs& ws, const MoeExl3PCfg& cfg, cudaStream_t st) {
  __half* const xh = reinterpret_cast<__half*>(ws.dout);  // Aliases ws.dout [P, D] during W1 & W3!
  const int maxt64 = E + P / 33 + 1;
  const int maxt32 = std::min(E, P / 17 + 1);
  const int maxt16 = E;

  if (cfg.phases & 4) {
    const int ncb_up = I / 128;
    const int gcb_up = 1;
    const int nbg_up = ncb_up;
    const dim3 g_pre((D / 128 + 7) / 8, P);

    // 1. W1: pre_had(suh1) -> xh, then xh @ w1 -> had128*svh1 -> ws.gate
    k_moe_exl3_pf_pre_had<<<g_pre, 256, 0, st>>>(x, w.suh1, ws.perm_tok, ws.perm_exp, xh, P, D);
    k_moe_exl3_pf_gemm_mmas<BPW, 4, 0><<<dim3(nbg_up, maxt64), 256, 0, st>>>(
        w.w1, xh, w.svh1, nullptr, ws.n64, ws.tiles64, I, D, 0, ncb_up, gcb_up, ws);
    k_moe_exl3_pf_gemm_mmas<BPW, 2, 0><<<dim3(nbg_up, maxt32), 256, 0, st>>>(
        w.w1, xh, w.svh1, nullptr, ws.n32, ws.tiles32, I, D, 0, ncb_up, gcb_up, ws);
    k_moe_exl3_pf_gemm_mmas<BPW, 1, 0><<<dim3(nbg_up, maxt16), 256, 0, st>>>(
        w.w1, xh, w.svh1, nullptr, ws.n16, ws.tiles16, I, D, 0, ncb_up, gcb_up, ws);

    // 2. W3: pre_had(suh3) -> xh, then xh @ w3 + ws.gate -> SwiGLU*rw*suh2 -> had128 -> ws.hh
    k_moe_exl3_pf_pre_had<<<g_pre, 256, 0, st>>>(x, w.suh3, ws.perm_tok, ws.perm_exp, xh, P, D);
    k_moe_exl3_pf_gemm_mmas<BPW, 4, 1><<<dim3(nbg_up, maxt64), 256, 0, st>>>(
        w.w3, xh, w.svh3, w.suh2, ws.n64, ws.tiles64, I, D, 0, ncb_up, gcb_up, ws);
    k_moe_exl3_pf_gemm_mmas<BPW, 2, 1><<<dim3(nbg_up, maxt32), 256, 0, st>>>(
        w.w3, xh, w.svh3, w.suh2, ws.n32, ws.tiles32, I, D, 0, ncb_up, gcb_up, ws);
    k_moe_exl3_pf_gemm_mmas<BPW, 1, 1><<<dim3(nbg_up, maxt16), 256, 0, st>>>(
        w.w3, xh, w.svh3, w.suh2, ws.n16, ws.tiles16, I, D, 0, ncb_up, gcb_up, ws);
  }

  if (cfg.phases & 8) {
    const int cb_start = cfg.col0 / 128;
    const int ncb_sub = cfg.cols ? (cfg.cols / 128) : (D / 128 - cb_start);
    const int gcb_dn = (ncb_sub >= 4 && (ncb_sub % 2 == 0)) ? 2 : 1;
    const int nbg_dn = (ncb_sub + gcb_dn - 1) / gcb_dn;
    // 3. DOWN: ws.hh @ w2 -> had128*svh2 -> bf16 ws.dout (columns [col0, col0+cols))
    k_moe_exl3_pf_gemm_mmas<BPW, 4, 2><<<dim3(nbg_dn, maxt64), 256, 0, st>>>(
        w.w2, ws.hh, w.svh2, nullptr, ws.n64, ws.tiles64, D, I, cb_start, ncb_sub, gcb_dn, ws);
    k_moe_exl3_pf_gemm_mmas<BPW, 2, 2><<<dim3(nbg_dn, maxt32), 256, 0, st>>>(
        w.w2, ws.hh, w.svh2, nullptr, ws.n32, ws.tiles32, D, I, cb_start, ncb_sub, gcb_dn, ws);
    k_moe_exl3_pf_gemm_mmas<BPW, 1, 2><<<dim3(nbg_dn, maxt16), 256, 0, st>>>(
        w.w2, ws.hh, w.svh2, nullptr, ws.n16, ws.tiles16, D, I, cb_start, ncb_sub, gcb_dn, ws);
  }
}

size_t moe_exl3_prefill_workspace_bytes(int M, int E, int D, int I) {
  return carve_moe_exl3_pf(nullptr, M, E, D, I).bytes;
}

void moe_exl3_prefill(const __nv_bfloat16* x, int M, const int* idx, const float* wts, int E,
                      const Exl3MoeWeights& w, int D, int I, int bpw, void* ws_buf, float* y, cudaStream_t st,
                      MoeExl3PCfg cfg) {
  if (M < 1 || E < kTopK || E > 1024 || D % 128 || I % 128 || cfg.col0 % 128 || cfg.cols % 128 || cfg.col0 + cfg.cols > D) {
    fprintf(stderr, "moe_exl3_prefill: bad shape M=%d E=%d D=%d I=%d col0=%d cols=%d\n", M, E, D, I, cfg.col0, cfg.cols);
    abort();
  }
  Exl3MoePfWs ws = carve_moe_exl3_pf(ws_buf, M, E, D, I);
  const int P = M * kTopK;
  if (cfg.phases & 1) {
    k_moe_exl3_pf_bucket<<<1, 1024, 0, st>>>(idx, P, E, ws);
    k_moe_exl3_pf_scatter<<<(P + 255) / 256, 256, 0, st>>>(idx, wts, P, ws);
    k_moe_exl3_pf_sortpos<<<(M + 255) / 256, 256, 0, st>>>(idx, M, ws);
  }
  if (cfg.phases & (4 | 8)) {
    if (bpw == 2) launch_moe_exl3_pf_impl<2>(x, w, P, E, D, I, ws, cfg, st);
    else if (bpw == 25) launch_moe_exl3_pf_impl<25>(x, w, P, E, D, I, ws, cfg, st);
    else if (bpw == 3) launch_moe_exl3_pf_impl<3>(x, w, P, E, D, I, ws, cfg, st);
    else if (bpw == 4) launch_moe_exl3_pf_impl<4>(x, w, P, E, D, I, ws, cfg, st);
    else { fprintf(stderr, "moe_exl3_prefill: unsupported bpw=%d\n", bpw); abort(); }
  }
  if ((cfg.phases & 16) && y)
    k_moe_exl3_pf_combine<<<dim3((D / 8 + 255) / 256, M), 256, 0, st>>>(M, D, ws, y);
  CUDA_CHECK(cudaGetLastError());
}

void moe_exl3_combine_rs(const comm::DevChannel& ch, void* ws_buf, const __nv_bfloat16* shout, int M, int E, int D,
                         int I, int rq, int col0, int cols, __nv_bfloat16* out, size_t ld_out, cudaStream_t st,
                         int blocks) {
  Exl3MoePfWs ws = carve_moe_exl3_pf(ws_buf, M, E, D, I);
  moe_combine_rs_raw(ch, ws.dout, shout, ws.pos_srt, M, rq, col0, cols, out, ld_out, st, blocks);
}

}  // namespace dsk
