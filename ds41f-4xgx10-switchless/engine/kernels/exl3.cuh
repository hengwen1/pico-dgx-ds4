// EXL3 (ExLlamaV3) mul1 trellis dequantization, 128-point Walsh-Hadamard transform,
// and FP16 MMA helpers for Jetson Thor (sm_110a) and GB10 (sm_121a).
#pragma once
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace dsk {
namespace exl3 {

constexpr uint32_t kMul1Mult = 0x83DCD12Du;  // 2212286765
constexpr float kInvSqrt128 = 0.08838834764831845f;

__device__ __forceinline__ uint32_t fshift(uint32_t b, uint32_t a, int shift) {
  uint64_t merged = ((uint64_t)a << 32) | (uint64_t)b;
  return (uint32_t)(merged >> shift);
}

template <int POS>
__device__ __forceinline__ uint32_t bfe16_const(uint32_t src) {
  if constexpr (POS == 0) return src & 0xffffu;
  else if constexpr (POS == 16) return src >> 16;
  else if constexpr (POS == 8) return __byte_perm(src, 0u, 0x7721u);
  else {
    uint32_t dst;
    asm("bfe.u32 %0, %1, %2, 16;" : "=r"(dst) : "r"(src), "n"(POS));
    return dst;
  }
}

template <int SHIFT>
__device__ __forceinline__ uint32_t fshf_imm(uint32_t lo, uint32_t hi) {
  uint32_t dst;
  asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(dst) : "r"(lo), "r"(hi), "n"(SHIFT));
  return dst;
}

// Decode two mul1 (cb = 2) 16-bit trellis states into half2.
// Native __dp4a byte-sum + single HFMA2 on Blackwell sm_110a / sm_121a.
__device__ __forceinline__ __half2 decode_mul1_2(uint32_t w0, uint32_t w1) {
  const uint32_t x0 = w0 * kMul1Mult;
  const uint32_t x1 = w1 * kMul1Mult;
  constexpr uint32_t acc = 0x6400u;  // 0x6400 -> fp16 1024.0 .. 0x67FF -> 2047.0
  const uint32_t sum0 = __dp4a(x0, 0x01010101u, acc);
  const uint32_t sum1 = __dp4a(x1, 0x01010101u, acc);
  const uint32_t packed = __byte_perm(sum0, sum1, 0x5410u);
  const uint32_t k_inv = 0x1eee1eeeu;   // fp16(0x1eee) = 0.00677
  const uint32_t k_bias = 0xc931c931u;  // fp16(0xc931) = -10.39
  return __hfma2(*reinterpret_cast<const __half2*>(&packed),
                 *reinterpret_cast<const __half2*>(&k_inv),
                 *reinterpret_cast<const __half2*>(&k_bias));
}

template <int WORDS>
__device__ __forceinline__ int wrap_idx(int i) {
  return i >= WORDS ? i - WORDS : i;
}

// Decode 4 consecutive trellis states for bpw in {5, 6} -> two half2s (frag[0..1]).
template <int BPW>
__device__ __forceinline__ void dq4_mul1(const uint32_t* ptr, int t_offset, __half2 frag[2]) {
  constexpr int WORDS = BPW * 8;  // 256 * BPW / 32
  const int b0 = (t_offset + 257) * BPW - 16;
  const int b2 = b0 + 3 * BPW + 16;
  const int i0 = b0 >> 5;
  const int i2 = (b2 - 1) >> 5;
  const int s2 = (-b2) & 31;
  const uint32_t a = ptr[wrap_idx<WORDS>(i0)];
  const uint32_t b = ptr[wrap_idx<WORDS>(i2)];
  const uint32_t w3 = __funnelshift_r(b, a, s2) & 0xffffu;
  const uint32_t w2 = fshift(b, a, s2 + BPW) & 0xffffu;
  const uint32_t w1 = fshift(b, a, s2 + BPW * 2) & 0xffffu;
  const uint32_t w0 = fshift(b, a, s2 + BPW * 3) & 0xffffu;
  frag[0] = decode_mul1_2(w0, w1);
  frag[1] = decode_mul1_2(w2, w3);
}

// Decode 8 consecutive trellis states for lane `lane = t_offset >> 3` of a 16x16 tile
// directly into two m16n8k16.f16 B-fragments (frag0: cols 0..7, frag1: cols 8..15).
template <int BPW>
__device__ __forceinline__ void dq8_mul1(const uint32_t* ptr, int lane, __half2 frag0[2], __half2 frag1[2]) {
  const int t_offset = lane << 3;
  if constexpr (BPW == 2) {
    const uint32_t i1 = t_offset >> 4;
    const uint32_t i0 = (i1 + 15u) & 15u;
    const uint32_t a = ptr[i0], b0 = ptr[i1];
    const uint32_t b = __funnelshift_r(b0, a, ((~t_offset) & 8) << 1);
    const uint32_t w7 = b & 0xffffu;
    const uint32_t w6 = bfe16_const<2>(b);
    const uint32_t w5 = bfe16_const<4>(b);
    const uint32_t w4 = bfe16_const<6>(b);
    const uint32_t w3 = bfe16_const<8>(b);
    const uint32_t w2 = bfe16_const<10>(b);
    const uint32_t w1 = bfe16_const<12>(b);
    const uint32_t w0 = bfe16_const<14>(b);
    frag0[0] = decode_mul1_2(w0, w1);
    frag0[1] = decode_mul1_2(w2, w3);
    frag1[0] = decode_mul1_2(w4, w5);
    frag1[1] = decode_mul1_2(w6, w7);
  } else if constexpr (BPW == 25) {
    // 2.5 bpw (K2 = 5, 20 uint32 words/tile): alternating 2-bit (even) and 3-bit (odd) steps (0xAAAA).
    constexpr int WORDS = 20;
    const int e_hi = (lane + 1) * 20;
    const int i1 = (e_hi - 1) >> 5;
    const int i0 = i1 == 0 ? (WORDS - 1) : (i1 - 1);
    const int s2 = (-e_hi) & 31;
    const uint32_t a = ptr[i0], b = ptr[i1];
    const uint32_t t7 = __funnelshift_r(b, a, s2);
    const uint32_t w7 = t7 & 0xffffu;
    const uint32_t w6 = bfe16_const<3>(t7);
    const uint32_t w5 = bfe16_const<5>(t7);
    const uint32_t w4 = bfe16_const<8>(t7);
    const uint32_t w3 = bfe16_const<10>(t7);
    const uint32_t w2 = bfe16_const<13>(t7);
    const uint32_t w1 = bfe16_const<15>(t7);
    const uint32_t w0 = fshf_imm<18>(t7, a >> s2) & 0xffffu;
    frag0[0] = decode_mul1_2(w0, w1);
    frag0[1] = decode_mul1_2(w2, w3);
    frag1[0] = decode_mul1_2(w4, w5);
    frag1[1] = decode_mul1_2(w6, w7);
  } else if constexpr (BPW == 3) {
    constexpr int WORDS = 24;
    const int b1 = (t_offset + 257) * 3;
    const int b0 = b1 - 16;
    const int b2 = b1 + 21;
    const int i0 = b0 >> 5;
    const int i2 = (b2 - 1) >> 5;
    const int s2 = (-b2) & 31;
    const uint32_t a = ptr[wrap_idx<WORDS>(i0)];
    const uint32_t b = ptr[wrap_idx<WORDS>(i2)];
    const uint32_t t7 = __funnelshift_r(b, a, s2);
    const uint32_t w7 = t7 & 0xffffu;
    const uint32_t w6 = bfe16_const<3>(t7);
    const uint32_t w5 = bfe16_const<6>(t7);
    const uint32_t w4 = bfe16_const<9>(t7);
    const uint32_t t3 = fshf_imm<12>(t7, a >> s2);
    const uint32_t w3 = t3 & 0xffffu;
    const uint32_t w2 = bfe16_const<3>(t3);
    const uint32_t w1 = bfe16_const<6>(t3);
    const uint32_t w0 = bfe16_const<9>(t3);
    frag0[0] = decode_mul1_2(w0, w1);
    frag0[1] = decode_mul1_2(w2, w3);
    frag1[0] = decode_mul1_2(w4, w5);
    frag1[1] = decode_mul1_2(w6, w7);
  } else if constexpr (BPW == 4) {
    const uint32_t i1 = t_offset >> 3;
    const uint32_t i0 = (i1 + 31u) & 31u;
    const uint32_t a = ptr[i0], b = ptr[i1];
    const uint32_t s = fshf_imm<20>(b, a);
    const uint32_t w7 = b & 0xffffu;
    const uint32_t w6 = bfe16_const<4>(b);
    const uint32_t w5 = bfe16_const<8>(b);
    const uint32_t w4 = bfe16_const<12>(b);
    const uint32_t w3 = bfe16_const<16>(b);
    const uint32_t w2 = s & 0xffffu;
    const uint32_t w1 = bfe16_const<4>(s);
    const uint32_t w0 = bfe16_const<8>(s);
    frag0[0] = decode_mul1_2(w0, w1);
    frag0[1] = decode_mul1_2(w2, w3);
    frag1[0] = decode_mul1_2(w4, w5);
    frag1[1] = decode_mul1_2(w6, w7);
  } else if constexpr (BPW == 5) {
    // Direct 3-word decode (40 bits/lane, byte-aligned shift sh in {0,8,16,24}, zero 64-bit shifts).
    constexpr int WORDS = 40;
    const int b_hi = (lane + 1) * 40;
    const int i2 = (b_hi - 1) >> 5;
    const int i1 = i2 - 1;
    const int i0 = i1 == 0 ? (WORDS - 1) : (i1 - 1);
    const int sh = (-b_hi) & 31;
    const uint32_t u0 = ptr[i0], u1 = ptr[i1], u2 = ptr[i2];
    const uint32_t lo = __funnelshift_r(u2, u1, sh);
    const uint32_t hi = __funnelshift_r(u1, u0, sh);
    const uint32_t m = fshf_imm<20>(lo, hi);
    const uint32_t w7 = lo & 0xffffu;
    const uint32_t w6 = bfe16_const<5>(lo);
    const uint32_t w5 = bfe16_const<10>(lo);
    const uint32_t w4 = bfe16_const<15>(lo);
    const uint32_t w3 = m & 0xffffu;
    const uint32_t w2 = bfe16_const<5>(m);
    const uint32_t w1 = bfe16_const<10>(m);
    const uint32_t w0 = bfe16_const<15>(m);
    frag0[0] = decode_mul1_2(w0, w1);
    frag0[1] = decode_mul1_2(w2, w3);
    frag1[0] = decode_mul1_2(w4, w5);
    frag1[1] = decode_mul1_2(w6, w7);
  } else if constexpr (BPW == 6) {
    // Direct 3-word decode (48 bits/lane, halfword-aligned shift sh in {0,16}, zero 64-bit shifts).
    constexpr int WORDS = 48;
    const int b_hi = (lane + 1) * 48;
    const int i2 = (b_hi - 1) >> 5;
    const int i1 = i2 - 1;
    const int i0 = i1 == 0 ? (WORDS - 1) : (i1 - 1);
    const int sh = ((lane + 1) & 1) << 4;
    const uint32_t u0 = ptr[i0], u1 = ptr[i1], u2 = ptr[i2];
    const uint32_t lo = __funnelshift_r(u2, u1, sh);
    const uint32_t hi = __funnelshift_r(u1, u0, sh);
    const uint32_t m = fshf_imm<18>(lo, hi);
    const uint32_t w7 = lo & 0xffffu;
    const uint32_t w6 = bfe16_const<6>(lo);
    const uint32_t w5 = bfe16_const<12>(lo);
    const uint32_t w4 = m & 0xffffu;
    const uint32_t w3 = bfe16_const<6>(m);
    const uint32_t w2 = bfe16_const<12>(m);
    const uint32_t w1 = bfe16_const<4>(hi);
    const uint32_t w0 = bfe16_const<10>(hi);
    frag0[0] = decode_mul1_2(w0, w1);
    frag0[1] = decode_mul1_2(w2, w3);
    frag1[0] = decode_mul1_2(w4, w5);
    frag1[1] = decode_mul1_2(w6, w7);
  } else if constexpr (BPW == 7) {
    const int i0 = (56 * lane + 1783) >> 5;
    const int idx0 = i0 >= 56 ? i0 - 56 : i0;
    const int idx1 = idx0 == 55 ? 0 : idx0 + 1;
    const int idx2 = idx1 == 55 ? 0 : idx1 + 1;
    const uint32_t u0 = ptr[idx0], u1 = ptr[idx1], u2 = ptr[idx2];
    const int sh = ((lane + 1) & 3) << 3;
    const uint32_t lo = __funnelshift_r(u2, u1, sh);
    const uint32_t mid = __funnelshift_r(u1, u0, sh);
    const uint32_t hi = u0 >> sh;
    const uint32_t m0 = fshf_imm<21>(lo, mid);
    const uint32_t w7 = lo & 0xffffu;
    const uint32_t w6 = bfe16_const<7>(lo);
    const uint32_t w5 = bfe16_const<14>(lo);
    const uint32_t w4 = m0 & 0xffffu;
    const uint32_t w3 = bfe16_const<7>(m0);
    const uint32_t w2 = bfe16_const<14>(m0);
    const uint32_t w1 = bfe16_const<10>(mid);
    const uint32_t w0 = fshf_imm<17>(mid, hi) & 0xffffu;
    frag0[0] = decode_mul1_2(w0, w1);
    frag0[1] = decode_mul1_2(w2, w3);
    frag1[0] = decode_mul1_2(w4, w5);
    frag1[1] = decode_mul1_2(w6, w7);
  } else if constexpr (BPW == 8) {
    const uint32_t u0 = ptr[(2 * lane + 63) & 63];
    const uint32_t u1 = ptr[(2 * lane) & 63];
    const uint32_t u2 = ptr[(2 * lane + 1) & 63];
    const uint32_t w7 = u2 & 0xffffu;
    const uint32_t w6 = bfe16_const<8>(u2);
    const uint32_t w5 = bfe16_const<16>(u2);
    const uint32_t w4 = fshf_imm<24>(u2, u1) & 0xffffu;
    const uint32_t w3 = u1 & 0xffffu;
    const uint32_t w2 = bfe16_const<8>(u1);
    const uint32_t w1 = bfe16_const<16>(u1);
    const uint32_t w0 = fshf_imm<24>(u1, u0) & 0xffffu;
    frag0[0] = decode_mul1_2(w0, w1);
    frag0[1] = decode_mul1_2(w2, w3);
    frag1[0] = decode_mul1_2(w4, w5);
    frag1[1] = decode_mul1_2(w6, w7);
  }
}

// 128-point normalized Walsh-Hadamard transform across one warp (4 floats per lane, lane*4 + 0..3).
__device__ __forceinline__ void had128_warp(float& v0, float& v1, float& v2, float& v3, int lane) {
  const float s0 = v0 + v1, d0 = v0 - v1;
  const float s1 = v2 + v3, d1 = v2 - v3;
  float h0 = s0 + s1, h1 = d0 + d1, h2 = s0 - s1, h3 = d0 - d1;
#pragma unroll
  for (int i = 1; i < 32; i <<= 1) {
    uint32_t i0 = __float_as_uint(h0), i1 = __float_as_uint(h1);
    uint32_t i2 = __float_as_uint(h2), i3 = __float_as_uint(h3);
    const uint64_t h01 = (uint64_t)i0 | ((uint64_t)i1 << 32);
    const uint64_t h23 = (uint64_t)i2 | ((uint64_t)i3 << 32);
    const uint64_t ph01 = __shfl_xor_sync(0xffffffffu, h01, i);
    const uint64_t ph23 = __shfl_xor_sync(0xffffffffu, h23, i);
    const float ph0 = __uint_as_float((uint32_t)ph01);
    const float ph1 = __uint_as_float((uint32_t)(ph01 >> 32));
    const float ph2 = __uint_as_float((uint32_t)ph23);
    const float ph3 = __uint_as_float((uint32_t)(ph23 >> 32));
    const uint32_t sfm = (lane & i) ? 0x80000000u : 0u;
    h0 = __uint_as_float(i0 ^ sfm) + ph0;
    h1 = __uint_as_float(i1 ^ sfm) + ph1;
    h2 = __uint_as_float(i2 ^ sfm) + ph2;
    h3 = __uint_as_float(i3 ^ sfm) + ph3;
  }
  v0 = h0 * kInvSqrt128;
  v1 = h1 * kInvSqrt128;
  v2 = h2 * kInvSqrt128;
  v3 = h3 * kInvSqrt128;
}

// D += A(16x16, f16) * B(16x8, f16), fp32 accumulation.
__device__ __forceinline__ void mma_f16(float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                        uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

}  // namespace exl3
}  // namespace dsk
