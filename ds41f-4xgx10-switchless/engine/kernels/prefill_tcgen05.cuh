// sm_110a (Jetson Thor) 5th-gen Blackwell tcgen05.mma + TMEM prefill kernels.
// Included inside namespace dsk { namespace { ... } } in engine/kernels/prefill.cu when DSGB10_SM110 is defined.
#pragma once

namespace tc5 {

__device__ __forceinline__ uint64_t smem_desc(uint32_t smem_addr, uint32_t lbo, uint32_t sbo) {
  uint64_t d = 0;
  d |= (uint64_t)((smem_addr >> 4) & 0x3FFFu);
  d |= (uint64_t)((lbo >> 4) & 0x3FFFu) << 16;
  d |= (uint64_t)((sbo >> 4) & 0x3FFFu) << 32;
  d |= (uint64_t)(1u) << 46;  // Blackwell descriptor version
  return d;
}

__device__ __forceinline__ uint64_t smem_desc_swz128(uint32_t smem_addr) {
  uint64_t d = 0;
  d |= (uint64_t)((smem_addr >> 4) & 0x3FFFu);
  d |= (uint64_t)(1u) << 16;                  // LBO >> 4 = 1
  d |= (uint64_t)(1024u >> 4) << 32;          // SBO = 8 * 128B = 1024B
  d |= (uint64_t)(1u) << 46;                  // Blackwell descriptor version
  d |= (uint64_t)(2u) << 61;                  // SWIZZLE_128B
  return d;
}

__device__ __forceinline__ uint64_t smem_desc_swz64(uint32_t smem_addr) {
  uint64_t d = 0;
  d |= (uint64_t)((smem_addr >> 4) & 0x3FFFu);
  d |= (uint64_t)(1u) << 16;                  // LBO >> 4 = 1
  d |= (uint64_t)(512u >> 4) << 32;           // SBO = 8 * 64B = 512B
  d |= (uint64_t)(1u) << 46;                  // Blackwell descriptor version
  d |= (uint64_t)(4u) << 61;                  // SWIZZLE_64B (cs = c ^ ((r >> 1) & 3))
  return d;
}

__device__ __forceinline__ void mbar_init(uint64_t* m, uint32_t count = 1) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_addr(m)), "r"(count) : "memory");
}

__device__ __forceinline__ void mbar_wait(uint64_t* m, uint32_t parity) {
  asm volatile("{\n .reg .pred p;\n WAIT:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT;\n}\n"
               ::"r"(smem_addr(m)), "r"(parity) : "memory");
}

__device__ __forceinline__ void fence_async_smem() {
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}

__device__ __forceinline__ void tmem_alloc(uint32_t* smem_out, uint32_t ncols) {
  asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;\n"
               ::"r"(smem_addr(smem_out)), "r"(ncols) : "memory");
}

__device__ __forceinline__ void tmem_dealloc(uint32_t base, uint32_t ncols) {
  asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;\n" ::"r"(base), "r"(ncols) : "memory");
}

__device__ __forceinline__ void tmem_commit(uint64_t* m) {
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n"
               ::"r"(smem_addr(m)) : "memory");
}

__device__ __forceinline__ void tmem_st_x2(uint32_t addr, uint32_t v0, uint32_t v1) {
  asm volatile("tcgen05.st.sync.aligned.32x32b.x2.b32 [%0], {%1,%2};\n" ::"r"(addr), "r"(v0), "r"(v1) : "memory");
}

__device__ __forceinline__ void tmem_st_x4(uint32_t addr, uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3) {
  asm volatile("tcgen05.st.sync.aligned.32x32b.x4.b32 [%0], {%1,%2,%3,%4};\n"
               ::"r"(addr), "r"(v0), "r"(v1), "r"(v2), "r"(v3) : "memory");
}

__device__ __forceinline__ void tmem_st_x8(uint32_t addr, const uint32_t (&v)[8]) {
  asm volatile("tcgen05.st.sync.aligned.32x32b.x8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};\n"
               ::"r"(addr), "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]), "r"(v[4]), "r"(v[5]), "r"(v[6]), "r"(v[7])
               : "memory");
}

__device__ __forceinline__ void tmem_wait_st() {
  asm volatile("tcgen05.wait::st.sync.aligned;\n" ::: "memory");
}

__device__ __forceinline__ void tmem_ld_x8(uint32_t addr, float (&v)[8]) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
               : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]),
                 "=f"(v[4]), "=f"(v[5]), "=f"(v[6]), "=f"(v[7])
               : "r"(addr));
}

__device__ __forceinline__ void tmem_wait_ld() {
  asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
}

__device__ __forceinline__ void mma_mxf8f6f4(uint32_t tD, uint64_t dA, uint64_t dB, uint32_t idesc,
                                             uint32_t tSFA, uint32_t tSFB, uint32_t accum) {
  asm volatile("{ .reg .pred p; setp.ne.u32 p, %6, 0;\n"
               "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.scale_vec::1X "
               "[%0], %1, %2, %3, [%4], [%5], p; }\n"
               ::"r"(tD), "l"(dA), "l"(dB), "r"(idesc), "r"(tSFA), "r"(tSFB), "r"(accum) : "memory");
}

__device__ __forceinline__ void mma_bf16(uint32_t tD, uint64_t dA, uint64_t dB, uint32_t idesc, uint32_t accum) {
  asm volatile("{ .reg .pred p; setp.ne.u32 p, %4, 0;\n"
               "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p; }\n"
               ::"r"(tD), "l"(dA), "l"(dB), "r"(idesc), "r"(accum) : "memory");
}

// =============================================================================================
// 1. Dense FP8 x FP8 block-scaled GEMM (gemm_fp8_p, gemm_fp8_swiglu_p)
// BM = 128, BN in {64, 128, 256}, BK in {64, 128}, STAGES = 4 (BK=64) or 3 (BK=128).
// Coalesced A loads (BK/16 contiguous threads per row -> 64B or 128B per row) + register-prefetched scales.
template <int BN, int BK, int STAGES, int EPI>
__global__ void __launch_bounds__(128) k_gemm_fp8_tc5(GemmArgs a) {
  constexpr int BM = 128;
  constexpr int K16 = BK / 16;          // 4 (BK=64) or 8 (BK=128)
  constexpr int KS = BK / 32;           // 2 or 4 K=32 scale blocks per stage
  constexpr int SA = K16 * BM * 16;     // 8 KiB (BK=64) or 16 KiB (BK=128)
  constexpr int SB = K16 * BN * 16;
  constexpr int STG = SA + SB;
  constexpr int SFBC = BN / 32;         // 2, 4, or 8 TMEM cols per stage
  constexpr int SFB_STR = SFBC < 4 ? 4 : SFBC;
  constexpr uint32_t kTmemCols = BN == 64 ? 128 : BN == 128 ? 256 : 512;
  constexpr int A_IT = (BM * K16) / 128;  // 4 (BK=64) or 8 (BK=128)
  constexpr int B_IT = (BN * K16) / 128;  // 2..16

  extern __shared__ __align__(1024) uint8_t smem[];
  __shared__ uint32_t tmem_base;
  __shared__ uint64_t mbar[STAGES];

  const int tid = threadIdx.x;
  const int M = a.M, K = a.K, KT = K / BK, KB = K / 32, P64 = K / 64;
  const int m0 = blockIdx.y * BM, nt = blockIdx.x;
  int si = 0;
  if (EPI == kEpiBf16)
    while (si + 1 < a.nseg && nt >= a.tile0[si + 1]) ++si;
  const int n_base = EPI == kEpiSwiglu ? nt * (BN / 2) : (nt - a.tile0[si]) * BN;

  auto wrow = [&](int r, const Fp8Seg*& sg) {
    if (EPI == kEpiSwiglu) {
      sg = &a.seg[r >= BN / 2];
      return n_base + (r >= BN / 2 ? r - BN / 2 : r);
    }
    sg = &a.seg[si];
    return n_base + r;
  };

  if (tid < STAGES) mbar_init(&mbar[tid], 1);
  if (tid < 32) tmem_alloc(&tmem_base, kTmemCols);
  __syncthreads();

  const uint32_t tD = tmem_base;
  const uint32_t tSFA0 = tmem_base + BN;
  const uint32_t tSFB0 = tSFA0 + 4 * STAGES;

  // Coalesced A pointers: K16 consecutive threads read 1 entire row of BK bytes (64B or 128B)!
  // When BK == 128, use SWIZZLE_128B row-major [BM][128] (ZERO SMEM bank conflicts!)
  const uint8_t* asrc[A_IT];
  uint32_t adst_off[A_IT];
  bool aok[A_IT];
#pragma unroll
  for (int j = 0; j < A_IT; ++j) {
    const int i = tid + j * 128;
    const int r = i / K16, c = i % K16;
    const int row = m0 + r;
    aok[j] = row < M;
    asrc[j] = a.xq + (size_t)(aok[j] ? row : 0) * K + 16 * c;
    adst_off[j] = (BK == 128) ? (r * 128 + (c ^ (r & 7)) * 16) : (r * 64 + (c ^ ((r >> 1) & 3)) * 16);
  }

  // Coalesced B pointers (from L1 tile_fp8: [N/8][K/64][8 rows][64B]):
  const uint8_t* bsrc[B_IT];
  uint32_t bdst_off[B_IT];
#pragma unroll
  for (int j = 0; j < B_IT; ++j) {
    const int i = tid + j * 128;
    const int r = i / K16, c = i % K16;
    const Fp8Seg* sg;
    const int n = wrow(r, sg);
    bsrc[j] = sg->W + (size_t)(n >> 3) * P64 * 512 + (n & 7) * 64 + (c >> 2) * 512 + (c & 3) * 16;
    bdst_off[j] = SA + ((BK == 128) ? (r * 128 + (c ^ (r & 7)) * 16) : (r * 64 + (c ^ ((r >> 1) & 3)) * 16));
  }

  // Scale pointers (16-bit for BK=64, 32-bit for BK=128)
  using SfT = std::conditional_t<BK == 128, uint32_t, uint16_t>;
  const int r32 = tid & 31;
  const SfT* sfa_p[4];
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const int row = min(m0 + c * 32 + r32, M - 1);
    sfa_p[c] = reinterpret_cast<const SfT*>(a.xs + (size_t)row * KB);
  }
  const SfT* sfb_p[SFBC];
#pragma unroll
  for (int c = 0; c < SFBC; ++c) {
    const Fp8Seg* sg;
    const int n = wrow(c * 32 + r32, sg);
    sfb_p[c] = reinterpret_cast<const SfT*>(sg->S + (size_t)(n >> 5) * KB);
  }

  const uint32_t s_base = smem_addr(smem);
  constexpr size_t kBStep = (size_t)(BK / 64) * 512;

  auto load_smem = [&](int kt, int buf) {
    const uint32_t s0 = s_base + buf * STG;
#pragma unroll
    for (int j = 0; j < A_IT; ++j)
      cp_async16(s0 + adst_off[j], asrc[j] + (size_t)kt * BK, aok[j]);
#pragma unroll
    for (int j = 0; j < B_IT; ++j)
      cp_async16(s0 + bdst_off[j], bsrc[j] + (size_t)kt * kBStep, true);
    cp_async_commit();
  };

  uint32_t sfa_reg[4], sfb_reg[SFBC];
  auto fetch_scales = [&](int kt) {
#pragma unroll
    for (int c = 0; c < 4; ++c) sfa_reg[c] = __ldg(sfa_p[c] + kt);
#pragma unroll
    for (int c = 0; c < SFBC; ++c) sfb_reg[c] = __ldg(sfb_p[c] + kt);
  };
  auto commit_scales = [&](int buf) {
    tmem_st_x4(tSFA0 + buf * 4, sfa_reg[0], sfa_reg[1], sfa_reg[2], sfa_reg[3]);
    if constexpr (SFBC == 2) {
      tmem_st_x2(tSFB0 + buf * SFB_STR, sfb_reg[0], sfb_reg[1]);
    } else if constexpr (SFBC == 4) {
      tmem_st_x4(tSFB0 + buf * SFB_STR, sfb_reg[0], sfb_reg[1], sfb_reg[2], sfb_reg[3]);
    } else {
      tmem_st_x8(tSFB0 + buf * SFB_STR, sfb_reg);
    }
    tmem_wait_st();
  };

  pdl_launch_dependents();
  pdl_wait();

  // Fill STAGES - 1 stages ahead
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < KT) load_smem(s, s);
  }
  if (0 < KT) fetch_scales(0);

  constexpr uint32_t kIdescBase = (((uint32_t)BN >> 3) << 17) | (8u << 24) | (1u << 23);

  for (int kt = 0; kt < KT; ++kt) {
    const int b = kt % STAGES;
    const int rem = KT - 1 - kt;
    if (rem >= STAGES - 1) cp_async_wait<STAGES - 2>();
    else if (rem >= 2) cp_async_wait<2>();
    else if (rem == 1) cp_async_wait<1>();
    else cp_async_wait<0>();

    commit_scales(b);
    if (kt + 1 < KT) fetch_scales(kt + 1);
    fence_async_smem();
    __syncthreads();

    if (tid == 0) {
      const uint32_t sA_b = s_base + b * STG;
      const uint32_t sB_b = sA_b + SA;
      const uint32_t tSFA = tSFA0 + b * 4;
      const uint32_t tSFB = tSFB0 + b * SFB_STR;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const uint64_t dA = (BK == 128) ? smem_desc_swz128(sA_b + ks * 32) : smem_desc_swz64(sA_b + ks * 32);
        const uint64_t dB = (BK == 128) ? smem_desc_swz128(sB_b + ks * 32) : smem_desc_swz64(sB_b + ks * 32);
        mma_mxf8f6f4(tD, dA, dB,
                     kIdescBase | ((uint32_t)ks << 4) | ((uint32_t)ks << 29),
                     tSFA, tSFB, (kt > 0 || ks > 0) ? 1u : 0u);
      }
      tmem_commit(&mbar[b]);
    }

    const int nk = kt + STAGES - 1;
    if (nk < KT) {
      const int nb = nk % STAGES;
      if (nk >= STAGES) {
        if (tid == 0) mbar_wait(&mbar[nb], ((nk - STAGES) / STAGES) & 1u);
        __syncthreads();
      }
      load_smem(nk, nb);
    }
  }

  if (KT > 0) {
    if (tid == 0) mbar_wait(&mbar[(KT - 1) % STAGES], ((KT - 1) / STAGES) & 1u);
    __syncthreads();
  }

  // Epilogue: thread tid reads row (m0 + tid) directly from TMEM!
  const int erow = m0 + tid;
  const bool eok = erow < M;
  if constexpr (EPI == kEpiBf16) {
    const Fp8Seg& sg = a.seg[si];
    const size_t ld = sg.ld ? sg.ld : sg.N;
    __nv_bfloat16* const dst = eok ? sg.y + (size_t)erow * ld + n_base : nullptr;
#pragma unroll
    for (int c0 = 0; c0 < BN; c0 += 8) {
      float v[8];
      tmem_ld_x8(tD + c0, v);
      tmem_wait_ld();
      if (eok) {
        uint4 o;
        o.x = pack_bf16x2(v[0], v[1]);
        o.y = pack_bf16x2(v[2], v[3]);
        o.z = pack_bf16x2(v[4], v[5]);
        o.w = pack_bf16x2(v[6], v[7]);
        *reinterpret_cast<uint4*>(dst + c0) = o;
      }
    }
  } else {
    constexpr int HALF = BN / 2;
#pragma unroll
    for (int jb = 0; jb < HALF / 32; ++jb) {
      float h[32];
      float amax = 0.f;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        float gt[8], up[8];
        tmem_ld_x8(tD + jb * 32 + q * 8, gt);
        tmem_ld_x8(tD + HALF + jb * 32 + q * 8, up);
        tmem_wait_ld();
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float g_bf = __bfloat162float(__float2bfloat16_rn(gt[i]));
          const float u_bf = __bfloat162float(__float2bfloat16_rn(up[i]));
          const float hv = __bfloat162float(__float2bfloat16_rn(swiglu(g_bf, u_bf)));
          h[q * 8 + i] = hv;
          amax = fmaxf(amax, fabsf(hv));
        }
      }
      if (eok) {
        const uint32_t e = act_scale_byte(amax);
        uint4 q0, q1;
        auto pack4 = [&](int idx) -> uint32_t {
          return quant_e4m3(h[idx], e) | (quant_e4m3(h[idx + 1], e) << 8) |
                 (quant_e4m3(h[idx + 2], e) << 16) | (quant_e4m3(h[idx + 3], e) << 24);
        };
        q0.x = pack4(0);  q0.y = pack4(4);  q0.z = pack4(8);  q0.w = pack4(12);
        q1.x = pack4(16); q1.y = pack4(20); q1.z = pack4(24); q1.w = pack4(28);
        uint8_t* const hdst = a.hq + (size_t)erow * a.n_inter + n_base + jb * 32;
        *reinterpret_cast<uint4*>(hdst) = q0;
        *reinterpret_cast<uint4*>(hdst + 16) = q1;
        a.hs[(size_t)erow * (a.n_inter / 32) + n_base / 32 + jb] = (uint8_t)e;
      }
    }
  }

  __syncthreads();
  if (tid < 32) tmem_dealloc(tmem_base, kTmemCols);
}

template <int BN, int BK, int STAGES, int EPI>
void launch_gemm_fp8_tc5(const GemmArgs& a, int ntiles, cudaStream_t st) {
  constexpr size_t smem = (size_t)STAGES * ((size_t)(BK / 16) * 128 * 16 + (size_t)(BK / 16) * BN * 16);
  static bool attr = false;
  if (!attr) set_smem(k_gemm_fp8_tc5<BN, BK, STAGES, EPI>, smem), attr = true;
  launch_pdl(k_gemm_fp8_tc5<BN, BK, STAGES, EPI>, dim3(ntiles, (a.M + 127) / 128), dim3(128), smem, st, true, a);
}

// =============================================================================================
// 2. BF16 x BF16 (or FP8-widened-to-BF16) GEMM (gemm_bf16_p, gemm_bf16_rows_p, gemm_woa_p, gemm_fp8w_f32_p)
// Coalesced A loads (8 threads per row -> 128B full cache line per row!) + 3-stage pipeline.
template <int BN, bool WIDEN>
__global__ void __launch_bounds__(128) k_gemm16_tc5(G16Args a) {
  constexpr int BM = 128, STAGES = 3;
  constexpr int SA = 8 * BM * 16;   // 16384 B
  constexpr int SB = 8 * BN * 16;   // BN * 128 B
  constexpr int STG = SA + SB;
  constexpr uint32_t kTmemCols = BN == 64 ? 64 : BN == 128 ? 128 : 256;

  extern __shared__ __align__(1024) uint8_t smem[];
  __shared__ uint32_t tmem_base;
  __shared__ uint64_t mbar[STAGES];

  const int tid = threadIdx.x;
  const int M = a.M, K = a.K, KT = K / 64;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  const int xoff = (n0 / a.group_rows) * K;

  if (tid < STAGES) mbar_init(&mbar[tid], 1);
  if (tid < 32) tmem_alloc(&tmem_base, kTmemCols);
  __syncthreads();
  const uint32_t tD = tmem_base;

  // Coalesced A: 8 consecutive threads read 128B (64 bf16) of 1 row into SWIZZLE_128B SMEM!
  const uint8_t* asrc[8];
  uint32_t adst_off[8];
  bool aok[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int i = tid + j * 128;
    const int r = i >> 3, c = i & 7;
    const int row = m0 + r;
    aok[j] = row < M;
    asrc[j] = reinterpret_cast<const uint8_t*>(a.x + (size_t)(aok[j] ? row : 0) * a.lda + xoff + 8 * c);
    adst_off[j] = r * 128 + (c ^ (r & 7)) * 16;
  }

  constexpr int BN_IT = (BN * 8) / 128;
  const uint32_t s_base = smem_addr(smem);

  auto load_a = [&](int kt, int buf) {
    const uint32_t s0 = s_base + buf * STG;
#pragma unroll
    for (int j = 0; j < 8; ++j)
      cp_async16(s0 + adst_off[j], asrc[j] + (size_t)kt * 128, aok[j]);
  };

  auto load_b_direct = [&](int kt, int buf) {
    const uint32_t sB0 = s_base + buf * STG + SA;
#pragma unroll
    for (int j = 0; j < BN_IT; ++j) {
      const int i = tid + j * 128;
      const int r = i >> 3, c = i & 7, n = n0 + r;
      const uint8_t* src;
      if (a.ldw) {
        src = (n0 < a.N0 ? a.W + (size_t)n * a.ldw * 2 : a.W1 + (size_t)(n - a.N0) * a.ldw * 2) +
              (size_t)kt * 128 + 16 * c;
      } else {
        src = a.W + (size_t)(n >> 3) * (2 * KT) * 512 + (n & 7) * 64 +
              (size_t)kt * 1024 + (c >> 2) * 512 + 16 * (c & 3);
      }
      cp_async16(sB0 + r * 128 + (c ^ (r & 7)) * 16, src, true);
    }
  };

  // Pre-fetch FP8 weights into registers ahead of compute when WIDEN=true!
  uint2 wb_reg[WIDEN ? BN_IT : 1];
  uint32_t sb_reg[WIDEN ? BN_IT : 1];
  auto fetch_b_widen = [&](int kt) {
    if constexpr (WIDEN) {
#pragma unroll
      for (int j = 0; j < BN_IT; ++j) {
        const int i = tid + j * 128;
        const int r = i >> 3, c = i & 7, n = n0 + r;
        const uint8_t* src = a.W + (size_t)(n >> 3) * KT * 512 + (size_t)kt * 512 + (n & 7) * 64 + 8 * c;
        wb_reg[j] = __ldg(reinterpret_cast<const uint2*>(src));
        sb_reg[j] = __ldg(a.S + (size_t)(n >> 5) * (K / 32) + 2 * kt + (c >> 2));
      }
    }
  };
  auto store_b_widen = [&](int buf) {
    if constexpr (WIDEN) {
      uint8_t* const sB0 = smem + buf * STG + SA;
#pragma unroll
      for (int j = 0; j < BN_IT; ++j) {
        const int i = tid + j * 128;
        const int r = i >> 3, c = i & 7;
        uint32_t w[4];
        widen8(wb_reg[j], sb_reg[j], w);
        *reinterpret_cast<uint4*>(sB0 + r * 128 + (c ^ (r & 7)) * 16) = make_uint4(w[0], w[1], w[2], w[3]);
      }
    }
  };

  pdl_launch_dependents();
  pdl_wait();

  constexpr uint32_t kIdesc = (1u << 4) | (1u << 7) | (1u << 10) | (((uint32_t)BN >> 3) << 17) | (8u << 24);

  if (0 < KT) {
    load_a(0, 0);
    if constexpr (!WIDEN) load_b_direct(0, 0);
    cp_async_commit();
    if constexpr (WIDEN) fetch_b_widen(0);
  }
  if (1 < KT) {
    load_a(1, 1);
    if constexpr (!WIDEN) load_b_direct(1, 1);
    cp_async_commit();
  }

  for (int kt = 0; kt < KT; ++kt) {
    const int b = kt % STAGES;
    if (kt + 1 < KT) cp_async_wait<1>();
    else cp_async_wait<0>();
    if constexpr (WIDEN) {
      store_b_widen(b);
      if (kt + 1 < KT) fetch_b_widen(kt + 1);
    }
    fence_async_smem();
    __syncthreads();

    if (tid == 0) {
      const uint32_t sA_b = s_base + b * STG;
      const uint32_t sB_b = sA_b + SA;
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        mma_bf16(tD, smem_desc_swz128(sA_b + ks * 32), smem_desc_swz128(sB_b + ks * 32),
                 kIdesc, (kt > 0 || ks > 0) ? 1u : 0u);
      }
      tmem_commit(&mbar[b]);
    }

    const int nk = kt + 2;
    if (nk < KT) {
      const int nb = nk % STAGES;
      if (nk >= STAGES) {
        if (tid == 0) mbar_wait(&mbar[nb], ((nk - STAGES) / STAGES) & 1u);
        __syncthreads();
      }
      load_a(nk, nb);
      if constexpr (!WIDEN) load_b_direct(nk, nb);
      cp_async_commit();
    }
  }

  if (KT > 0) {
    if (tid == 0) mbar_wait(&mbar[(KT - 1) % STAGES], ((KT - 1) / STAGES) & 1u);
    __syncthreads();
  }

  const int erow = m0 + tid;
  const bool eok = erow < M;
  if (a.yf) {
    float* const dst = a.ldw ? (n0 < a.N0 ? a.yf + (size_t)erow * a.N0 + n0
                                          : a.yf1 + (size_t)erow * (a.N - a.N0) + (n0 - a.N0))
                             : a.yf + (size_t)erow * a.N + n0;
#pragma unroll
    for (int c0 = 0; c0 < BN; c0 += 8) {
      float v[8];
      tmem_ld_x8(tD + c0, v);
      tmem_wait_ld();
      if (eok) {
        if (a.rnd) {
#pragma unroll
          for (int i = 0; i < 8; ++i) v[i] = __bfloat162float(__float2bfloat16_rn(v[i]));
        }
        *reinterpret_cast<float4*>(dst + c0) = make_float4(v[0], v[1], v[2], v[3]);
        *reinterpret_cast<float4*>(dst + c0 + 4) = make_float4(v[4], v[5], v[6], v[7]);
      }
    }
  } else if (a.q) {
#pragma unroll
    for (int jb = 0; jb < BN / 32; ++jb) {
      float h[32];
      float amax = 0.f;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        float v[8];
        tmem_ld_x8(tD + jb * 32 + q * 8, v);
        tmem_wait_ld();
        if (a.yb && eok) {
          uint4 o;
          o.x = pack_bf16x2(v[0], v[1]); o.y = pack_bf16x2(v[2], v[3]);
          o.z = pack_bf16x2(v[4], v[5]); o.w = pack_bf16x2(v[6], v[7]);
          *reinterpret_cast<uint4*>(a.yb + (size_t)erow * a.N + n0 + jb * 32 + q * 8) = o;
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float hv = __bfloat162float(__float2bfloat16_rn(v[i]));
          h[q * 8 + i] = hv;
          amax = fmaxf(amax, fabsf(hv));
        }
      }
      if (eok) {
        const uint32_t e = act_scale_byte(amax);
        uint4 q0, q1;
        auto pack4 = [&](int idx) -> uint32_t {
          return quant_e4m3(h[idx], e) | (quant_e4m3(h[idx + 1], e) << 8) |
                 (quant_e4m3(h[idx + 2], e) << 16) | (quant_e4m3(h[idx + 3], e) << 24);
        };
        q0.x = pack4(0);  q0.y = pack4(4);  q0.z = pack4(8);  q0.w = pack4(12);
        q1.x = pack4(16); q1.y = pack4(20); q1.z = pack4(24); q1.w = pack4(28);
        uint8_t* const qdst = a.q + (size_t)erow * a.N + n0 + jb * 32;
        *reinterpret_cast<uint4*>(qdst) = q0;
        *reinterpret_cast<uint4*>(qdst + 16) = q1;
        a.qs[(size_t)erow * (a.N / 32) + (n0 / 32) + jb] = (uint8_t)e;
      }
    }
  } else if (a.yb) {
    __nv_bfloat16* const dst = eok ? a.yb + (size_t)erow * a.N + n0 : nullptr;
#pragma unroll
    for (int c0 = 0; c0 < BN; c0 += 8) {
      float v[8];
      tmem_ld_x8(tD + c0, v);
      tmem_wait_ld();
      if (eok) {
        uint4 o;
        o.x = pack_bf16x2(v[0], v[1]); o.y = pack_bf16x2(v[2], v[3]);
        o.z = pack_bf16x2(v[4], v[5]); o.w = pack_bf16x2(v[6], v[7]);
        *reinterpret_cast<uint4*>(dst + c0) = o;
      }
    }
  }

  __syncthreads();
  if (tid < 32) tmem_dealloc(tmem_base, kTmemCols);
}

template <int BN, bool WIDEN>
void launch_gemm16_tc5(const G16Args& a, cudaStream_t st) {
  constexpr size_t smem = (size_t)3 * (8 * 128 * 16 + 8 * BN * 16);
  static bool attr = false;
  if (!attr) set_smem(k_gemm16_tc5<BN, WIDEN>, smem), attr = true;
  launch_pdl(k_gemm16_tc5<BN, WIDEN>, dim3(a.N / BN, (a.M + 127) / 128), dim3(128), smem, st, true, a);
}

// =============================================================================================
// 3. Routed MoE Prefill UP (e2m1 w1/w3 x e4m3 xq -> SwiGLU * rw -> hq/hs)
// BK = 128 (KU = 2 tile_fp4 steps = 4 K=32 scale blocks per stage!), STAGES = 3 (72 KiB SMEM -> 3 CTAs/SM!),
// register double-buffered weights + scales + L2 prefetch ahead to saturate DRAM bandwidth!
template <bool H, bool CS = false>
__global__ void __launch_bounds__(128) k_moe_up_tc5(MoePArgs a) {
  constexpr int KU = 2, STAGES = 3;
  constexpr int NCH = kP1P / KU;    // 40 chunks of BK = 128
  constexpr int SA = 8 * 128 * 16;  // 16384 B (4 blocks of K=32 x 2 k16 b4x16_p64 x 128 rows x 16B)
  constexpr int SB = 8 * 64 * 16;   // 8192 B (8 k16 x 64 rows x 16B e4m3)
  constexpr int STG = SA + SB;      // 24576 B -> 3 stages = 72 KiB (3 CTAs/SM!)
  constexpr uint32_t kTmemCols = 128;

  extern __shared__ __align__(1024) uint8_t smem[];
  __shared__ int stok[kTileRows];
  __shared__ float srw[kTileRows];
  __shared__ uint32_t sfl[CS ? 8 : 1][3];
  __shared__ uint32_t tmem_base;
  __shared__ uint64_t mbar[STAGES];

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  pdl_launch_dependents();
  pdl_wait();

  const int tile = blockIdx.y;
  const int4 te = a.tiles[tile];
  if (tile >= *a.ntiles) return;
  const int e = te.x, base = te.y, rows = te.z, q = blockIdx.x;

  if (tid < kTileRows) {
    stok[tid] = tid < rows ? a.perm_tok[base + tid] : 0;
    srw[tid] = tid < rows ? a.perm_w[base + tid] : 0.f;
  }
  if constexpr (CS) {
    if (tid < 24) {
      const int u = tid / 3, widx = tid % 3;
      const int mat = u >> 2, nq = 4 * q + (u & 3);
      const size_t cbo = ((size_t)e * kT13P + nq) * kB13P;
      sfl[u][widx] = __ldg((mat ? a.w.c3.code : a.w.c1.code) + cbo + kP1P + widx);
    }
  }
  if (tid < STAGES) mbar_init(&mbar[tid], 1);
  if (tid < 32) tmem_alloc(&tmem_base, kTmemCols);
  __syncthreads();

  const uint32_t tD = tmem_base;
  const uint32_t tSFA0 = tmem_base + 64;  // 3 stages x 4 cols = cols 64..75
  const uint32_t tSFB0 = tmem_base + 76;  // 3 stages x 4 cols = cols 76..87 (4-col aligned!)

  const uint64_t pol_w = l2_policy((a.l2 & 1) && te.w <= kTileRows);

  const int nq = 4 * q + warp;
  const uint8_t* const w1p = a.w.w1 + (size_t)e * kW13P + ((size_t)nq * kP1P * 32 + lane) * 16;
  const uint8_t* const w3p = a.w.w3 + (size_t)e * kW13P + ((size_t)nq * kP1P * 32 + lane) * 16;
  const uint8_t* const wpf = (lane < 16 ? a.w.w1 : a.w.w3) + (size_t)e * kW13P + (size_t)nq * kP1P * 512 + (lane & 15) * 128;

  const int r32 = tid & 31, n16_l = r32 >> 4, hi8 = (r32 >> 3) & 1, gg = r32 & 7;
  const uint8_t* sfa_raw[4];
  const uint32_t* sfa_code[4];
  int sfa_u[4];
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const int mat = c >> 1;
    const int u = mat * 4 + (c & 1) * 2 + n16_l;
    const int nq_c = 4 * q + (c & 1) * 2 + n16_l;
    sfa_u[c] = u;
    sfa_raw[c] = (mat ? a.w.s3 : a.w.s1) + (size_t)e * kS13P + ((size_t)nq_c * kP1P * 8 + gg) * 4;
    if constexpr (CS)
      sfa_code[c] = (mat ? a.w.c3.code : a.w.c1.code) + ((size_t)e * kT13P + nq_c) * kB13P;
    else
      sfa_code[c] = nullptr;
  }

  // SFB: 32-bit load packs all 4 K=32 scales for BK=128!
  const uint32_t* const sfb_p0 = reinterpret_cast<const uint32_t*>(a.xs + (size_t)stok[r32] * kKB1P);
  const uint32_t* const sfb_p1 = reinterpret_cast<const uint32_t*>(a.xs + (size_t)stok[32 + r32] * kKB1P);

  // Coalesced B loads: 8 threads per row -> 128B full cache line per row, 4 rows per thread!
  const int bc = tid & 7, br0 = tid >> 3;  // 16 rows per pass x 4 passes = 64 rows
  const uint8_t* bsrc[4];
  bool bok[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int br = br0 + j * 16;
    bok[j] = br < rows;
    bsrc[j] = a.xq + (size_t)stok[br] * kDimP + 16 * bc;
  }

  const uint32_t s_base = smem_addr(smem);
  auto load_b = [&](int ch, int buf) {
    const uint32_t sB0 = s_base + buf * STG + SA;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int br = br0 + j * 16;
      cp_async16(sB0 + br * 128 + (bc ^ (br & 7)) * 16, bsrc[j] + (size_t)ch * 128, bok[j]);
    }
    cp_async_commit();
  };

  struct WBuf {
    uint4 w1[KU], w3[KU];
    uint32_t sfa[4];
    uint32_t sfb0, sfb1;
  };
  auto fetch_w = [&](WBuf& wb, int ch) {
    const int p0 = ch * KU;
#pragma unroll
    for (int u = 0; u < KU; ++u) {
      wb.w1[u] = ldg128<H>(w1p + (size_t)(p0 + u) * 512, pol_w);
      wb.w3[u] = ldg128<H>(w3p + (size_t)(p0 + u) * 512, pol_w);
    }
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      uint32_t s0, s1;
      if constexpr (CS) {
        const uint32_t f0 = (sfl[sfa_u[c]][p0 >> 5] >> (p0 & 31)) & 1u;
        const uint32_t f1 = (sfl[sfa_u[c]][(p0 + 1) >> 5] >> ((p0 + 1) & 31)) & 1u;
        s0 = ldg32_sel<H>(f0, 1u, sfa_raw[c] + (size_t)p0 * 32, sfa_code[c] + p0, pol_w);
        s1 = ldg32_sel<H>(f1, 1u, sfa_raw[c] + (size_t)(p0 + 1) * 32, sfa_code[c] + p0 + 1, pol_w);
        const uint32_t base4 = (c >> 1) ? a.w.c3.base4 : a.w.c1.base4;
        if (!f0) s0 = ((s0 >> gg) & 0x01010101u) + base4;
        if (!f1) s1 = ((s1 >> gg) & 0x01010101u) + base4;
      } else {
        s0 = ldg32<H>(sfa_raw[c] + (size_t)p0 * 32, pol_w);
        s1 = ldg32<H>(sfa_raw[c] + (size_t)(p0 + 1) * 32, pol_w);
      }
      wb.sfa[c] = ((s0 >> (16 * hi8)) & 0xFFFFu) | (((s1 >> (16 * hi8)) & 0xFFFFu) << 16);
    }
    wb.sfb0 = __ldg(sfb_p0 + ch);
    wb.sfb1 = __ldg(sfb_p1 + ch);
    if (const int pf = p0 + 6; pf < kP1P) {
      prefetch_l2(wpf + (size_t)pf * 512);
      prefetch_l2(wpf + (size_t)(pf + 1) * 512);
    }
  };

  auto store_w = [&](const WBuf& wb, int buf) {
    uint8_t* const sA0 = smem + buf * STG;
    const int k16 = t >> 1, b4 = (t & 1) * 4;
    const int r1 = 16 * warp + g, r3 = 64 + 16 * warp + g;
#pragma unroll
    for (int u = 0; u < KU; ++u) {
      const int su = 4 * u;
      *reinterpret_cast<uint32_t*>(sA0 + ((su + 0 + k16) * 128 + r1) * 16 + b4) = wb.w1[u].x;
      *reinterpret_cast<uint32_t*>(sA0 + ((su + 2 + k16) * 128 + r1) * 16 + b4) = wb.w1[u].y;
      *reinterpret_cast<uint32_t*>(sA0 + ((su + 0 + k16) * 128 + r1 + 8) * 16 + b4) = wb.w1[u].z;
      *reinterpret_cast<uint32_t*>(sA0 + ((su + 2 + k16) * 128 + r1 + 8) * 16 + b4) = wb.w1[u].w;
      *reinterpret_cast<uint32_t*>(sA0 + ((su + 0 + k16) * 128 + r3) * 16 + b4) = wb.w3[u].x;
      *reinterpret_cast<uint32_t*>(sA0 + ((su + 2 + k16) * 128 + r3) * 16 + b4) = wb.w3[u].y;
      *reinterpret_cast<uint32_t*>(sA0 + ((su + 0 + k16) * 128 + r3 + 8) * 16 + b4) = wb.w3[u].z;
      *reinterpret_cast<uint32_t*>(sA0 + ((su + 2 + k16) * 128 + r3 + 8) * 16 + b4) = wb.w3[u].w;
    }
    tmem_st_x4(tSFA0 + buf * 4, wb.sfa[0], wb.sfa[1], wb.sfa[2], wb.sfa[3]);
    tmem_st_x2(tSFB0 + buf * 4, wb.sfb0, wb.sfb1);
    tmem_wait_st();
  };

  // Unrolled by 2 with static WBuf w0, w1 -> ZERO local stack spilling (eliminates 192B spill!)
  WBuf w0, w1;
  load_b(0, 0);
  load_b(1, 1);
  fetch_w(w0, 0);
  fetch_w(w1, 1);

  constexpr uint32_t kIdescBase = (8u << 17) | (8u << 24) | (5u << 7) | (1u << 23);

  auto step_ch = [&](WBuf& wb, int ch) {
    const int b = ch % STAGES;
    if (ch + 1 < NCH) cp_async_wait<1>();
    else cp_async_wait<0>();
    store_w(wb, b);
    if (ch + 2 < NCH) fetch_w(wb, ch + 2);
    fence_async_smem();
    __syncthreads();

    if (tid == 0) {
      const uint32_t sA_b = s_base + b * STG;
      const uint32_t sB_b = sA_b + SA;
      const uint32_t tSFA = tSFA0 + b * 4;
      const uint32_t tSFB = tSFB0 + b * 4;
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        mma_mxf8f6f4(tD,
                     smem_desc(sA_b + 2 * ks * 128 * 16, 128 * 16, 128),
                     smem_desc_swz128(sB_b + ks * 32),
                     kIdescBase | ((uint32_t)ks << 4) | ((uint32_t)ks << 29),
                     tSFA, tSFB, (ch > 0 || ks > 0) ? 1u : 0u);
      }
      tmem_commit(&mbar[b]);
    }

    const int nch = ch + 2;
    if (nch < NCH) {
      const int nb = nch % STAGES;
      if (nch >= STAGES) {
        if (tid == 0) mbar_wait(&mbar[nb], ((nch - STAGES) / STAGES) & 1u);
        __syncthreads();
      }
      load_b(nch, nb);
    }
  };

  for (int ch = 0; ch < NCH; ch += 2) {
    step_ch(w0, ch);
    step_ch(w1, ch + 1);
  }

  if (tid == 0) mbar_wait(&mbar[(NCH - 1) % STAGES], ((NCH - 1) / STAGES) & 1u);
  __syncthreads();

  constexpr int LDS = 68;
  __nv_bfloat16* const sG = reinterpret_cast<__nv_bfloat16*>(smem);
  __nv_bfloat16* const sU = sG + kTileRows * LDS;
  const int mat = tid >> 6, col = tid & 63;
  __nv_bfloat16* const dst_s = mat ? sU : sG;
#pragma unroll
  for (int r0 = 0; r0 < 64; r0 += 8) {
    float v[8];
    tmem_ld_x8(tD + r0, v);
    tmem_wait_ld();
#pragma unroll
    for (int i = 0; i < 8; ++i)
      dst_s[(r0 + i) * LDS + col] = __float2bfloat16_rn(v[i]);
  }
  __syncthreads();

  for (int u = warp; u < rows * 2; u += 4) {
    const int r = u >> 1, jb = u & 1;
    const float gt = bf2f(sG[r * LDS + 32 * jb + lane]);
    const float up = bf2f(sU[r * LDS + 32 * jb + lane]);
    const float hv = __bfloat162float(__float2bfloat16_rn(srw[r] * swiglu(gt, up)));
    const uint32_t ex = act_scale_byte(warp_max(fabsf(hv)));
    a.hq[(size_t)(base + r) * kInterP + q * 64 + 32 * jb + lane] = (uint8_t)quant_e4m3(hv, ex);
    if (lane == 0) a.hs[(size_t)(base + r) * kKB2P + q * 2 + jb] = (uint8_t)ex;
  }

  __syncthreads();
  if (tid < 32) tmem_dealloc(tmem_base, kTmemCols);
}

// =============================================================================================
// 4. Routed MoE Prefill DOWN (e2m1 w2 x e4m3 hq -> bf16 dout, optional fused combine)
// Keeps hq [64][576] (36 KiB) in SMEM + hs [64][18] in TMEM, and double-buffers w2 in registers
// across all 9 steps of K=576 and across column blocks to saturate DRAM!
template <bool FUSED, bool H, bool CS = false>
__global__ void __launch_bounds__(128) k_moe_down_tc5(MoePArgs a) {
  constexpr int STAGES = 3;
  constexpr int SB_ALL = kP2P * 4 * 64 * 16;  // 36864 B (entire [64][576] hq!)
  constexpr int SA_STG = 4 * 128 * 16;        // 8192 B per stage (2 blocks of K=32 x 2 k16 b4x16_p64)
  constexpr uint32_t kTmemCols = 128;

  extern __shared__ __align__(1024) uint8_t smem[];
  __shared__ int sgrp[kTileRows], nsgrp;
  __shared__ uint32_t tmem_base;
  __shared__ uint64_t mbar[STAGES];

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  pdl_launch_dependents();
  pdl_wait();

  const int tile = FUSED ? blockIdx.x : blockIdx.y;
  const int4 te = a.tiles[tile];
  if (tile >= *a.ntiles) return;
  const int cb1 = a.cb0 + (FUSED ? blockIdx.y : blockIdx.x) * a.gcb;
  const int nb = min(a.gcb, a.cb0 + a.ncb - cb1);
  const int e = te.x, base = te.y, rows = te.z;

  const uint64_t pol_w = l2_policy((a.l2 & 2) && te.w <= kTileRows);
  const uint64_t pol_o = l2_policy(FUSED ? (a.l2 & 4 ? 2 : 0) : (a.l2 & 2 ? 1 : 0));

  if (tid < STAGES) mbar_init(&mbar[tid], 1);
  if (tid < 32) tmem_alloc(&tmem_base, kTmemCols);
  __syncthreads();

  const uint32_t tD = tmem_base;          // cols 0..63
  const uint32_t tSFA0 = tmem_base + 64;  // cols 64..75 (3 stages x 4 cols)
  const uint32_t tSFB0 = tmem_base + 76;  // cols 76..111 (9 steps x 4 cols, 4-col aligned!)

  const uint32_t s_base = smem_addr(smem);
  for (int i = tid; i < kTileRows * (kInterP / 16); i += 128) {
    const int r = i / (kInterP / 16), c16 = i % (kInterP / 16);
    const int p = c16 >> 2, c4 = c16 & 3;
    cp_async16(s_base + p * 4096 + r * 64 + (c4 ^ ((r >> 1) & 3)) * 16,
               a.hq + (size_t)(base + (r < rows ? r : 0)) * kInterP + 16 * c16, r < rows);
  }
  cp_async_commit();

  const int r32 = tid & 31, n16_l = r32 >> 4, hi8 = (r32 >> 3) & 1, gg = r32 & 7;
  const uint16_t* const hs0 = reinterpret_cast<const uint16_t*>(a.hs + (size_t)(base + (r32 < rows ? r32 : 0)) * kKB2P);
  const uint16_t* const hs1 = reinterpret_cast<const uint16_t*>(a.hs + (size_t)(base + (32 + r32 < rows ? 32 + r32 : 0)) * kKB2P);
#pragma unroll
  for (int p = 0; p < kP2P; ++p) {
    const uint32_t v0 = r32 < rows ? __ldg(hs0 + p) : 0x7F7Fu;
    const uint32_t v1 = (32 + r32) < rows ? __ldg(hs1 + p) : 0x7F7Fu;
    tmem_st_x2(tSFB0 + p * 4, v0, v1);
  }
  tmem_wait_st();
  cp_async_wait<0>();
  fence_async_smem();
  __syncthreads();

  uint8_t* const sA_ring = smem + SB_ALL;
  const uint32_t sA_ring_u32 = s_base + SB_ALL;
  constexpr uint32_t kIdescBase = (8u << 17) | (8u << 24) | (5u << 7) | (1u << 23);

  uint32_t step_ctr = 0;

  for (int bi = 0; bi < nb; ++bi) {
    const int ng = cb1 + bi;
    const int nq0 = 8 * ng + 2 * warp;
    const uint8_t* const wp0 = a.w.w2 + (size_t)e * kW2P + ((size_t)nq0 * kP2P * 32 + lane) * 16;
    const uint8_t* const wp1 = a.w.w2 + (size_t)e * kW2P + ((size_t)(nq0 + 1) * kP2P * 32 + lane) * 16;

    const uint8_t* sfa_raw[4];
    const uint32_t* sfa_code[4];
    uint32_t fl_c[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int nq_c = 8 * ng + c * 2 + n16_l;
      sfa_raw[c] = a.w.s2 + (size_t)e * kS2P + ((size_t)nq_c * kP2P * 8 + gg) * 4;
      if constexpr (CS) {
        sfa_code[c] = a.w.c2.code + ((size_t)e * kT2P + nq_c) * kB2P;
        fl_c[c] = __ldg(sfa_code[c] + kP2P);
      } else {
        sfa_code[c] = nullptr;
        fl_c[c] = 0;
      }
    }

    // Pipeline 3 steps of w2 in registers so all 9 steps of K=576 stream at full DRAM bandwidth!
    struct DStep { uint4 w0, w1; uint32_t sa[4]; };
    DStep dbuf[3];
    auto fetch_d = [&](DStep& d, int p) {
      d.w0 = ldg128<H>(wp0 + (size_t)p * 512, pol_w);
      d.w1 = ldg128<H>(wp1 + (size_t)p * 512, pol_w);
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        uint32_t sv;
        if constexpr (CS) {
          const uint32_t fl = (fl_c[c] >> p) & 1u;
          sv = ldg32_sel<H>(fl, 1u, sfa_raw[c] + (size_t)p * 32, sfa_code[c] + p, pol_w);
          if (!fl) sv = ((sv >> gg) & 0x01010101u) + a.w.c2.base4;
        } else {
          sv = ldg32<H>(sfa_raw[c] + (size_t)p * 32, pol_w);
        }
        d.sa[c] = (sv >> (16 * hi8)) & 0xFFFFu;
      }
    };

    fetch_d(dbuf[0], 0);
    fetch_d(dbuf[1], 1);
    fetch_d(dbuf[2], 2);

#pragma unroll
    for (int p = 0; p < kP2P; ++p) {
      const uint32_t sc = step_ctr;
      const int b = sc % STAGES;
      if (sc >= STAGES) {
        if (tid == 0) mbar_wait(&mbar[b], ((sc - STAGES) / STAGES) & 1u);
        __syncthreads();
      }

      const DStep& cur = dbuf[p % 3];
      uint8_t* const sA0 = sA_ring + b * SA_STG;
      const int k16 = t >> 1, b4 = (t & 1) * 4;
      const int r0 = 32 * warp + g, r1 = 32 * warp + 16 + g;
      *reinterpret_cast<uint32_t*>(sA0 + ((0 + k16) * 128 + r0) * 16 + b4) = cur.w0.x;
      *reinterpret_cast<uint32_t*>(sA0 + ((2 + k16) * 128 + r0) * 16 + b4) = cur.w0.y;
      *reinterpret_cast<uint32_t*>(sA0 + ((0 + k16) * 128 + r0 + 8) * 16 + b4) = cur.w0.z;
      *reinterpret_cast<uint32_t*>(sA0 + ((2 + k16) * 128 + r0 + 8) * 16 + b4) = cur.w0.w;
      *reinterpret_cast<uint32_t*>(sA0 + ((0 + k16) * 128 + r1) * 16 + b4) = cur.w1.x;
      *reinterpret_cast<uint32_t*>(sA0 + ((2 + k16) * 128 + r1) * 16 + b4) = cur.w1.y;
      *reinterpret_cast<uint32_t*>(sA0 + ((0 + k16) * 128 + r1 + 8) * 16 + b4) = cur.w1.z;
      *reinterpret_cast<uint32_t*>(sA0 + ((2 + k16) * 128 + r1 + 8) * 16 + b4) = cur.w1.w;

      tmem_st_x4(tSFA0 + b * 4, cur.sa[0], cur.sa[1], cur.sa[2], cur.sa[3]);
      if (p + 3 < kP2P) fetch_d(dbuf[p % 3], p + 3);
      tmem_wait_st();
      fence_async_smem();
      __syncthreads();

      if (tid == 0) {
        const uint32_t sA_b = sA_ring_u32 + b * SA_STG;
        const uint32_t sB_p = s_base + p * 4096;
        const uint32_t tSFA = tSFA0 + b * 4;
        const uint32_t tSFB = tSFB0 + p * 4;
        mma_mxf8f6f4(tD, smem_desc(sA_b, 128 * 16, 128), smem_desc_swz64(sB_p),
                     kIdescBase, tSFA, tSFB, p > 0 ? 1u : 0u);
        mma_mxf8f6f4(tD, smem_desc(sA_b + 2 * 128 * 16, 128 * 16, 128), smem_desc_swz64(sB_p + 32),
                     kIdescBase | (1u << 4) | (1u << 29), tSFA, tSFB, 1u);
        tmem_commit(&mbar[b]);
      }
      ++step_ctr;
    }

    const uint32_t last_sc = step_ctr - 1;
    if (tid == 0) mbar_wait(&mbar[last_sc % STAGES], (last_sc / STAGES) & 1u);
    __syncthreads();

    constexpr int LDO = 128 + 8;
    uint16_t* const sO = reinterpret_cast<uint16_t*>(sA_ring);  // 17.4 KiB <= 24 KiB!
#pragma unroll
    for (int r0 = 0; r0 < 64; r0 += 8) {
      float v[8];
      tmem_ld_x8(tD + r0, v);
      tmem_wait_ld();
#pragma unroll
      for (int i = 0; i < 8; ++i)
        sO[(r0 + i) * LDO + tid] = __bfloat16_as_ushort(__float2bfloat16_rn(v[i]));
    }
    __syncthreads();

    for (int i = tid; i < rows * 16; i += 128) {
      const int r = i >> 4, c8 = i & 15;
      stg128<H>(a.dout + (size_t)(base + r) * kDimP + ng * 128 + 8 * c8,
                *reinterpret_cast<const uint4*>(&sO[r * LDO + 8 * c8]), pol_o);
    }

    if constexpr (FUSED) {
      if (tid == 0) nsgrp = 0;
      __syncthreads();
      const int ngroups = (a.M + kGroupRows - 1) / kGroupRows;
      if (tid < rows) {
        const int m = a.perm_tok[base + tid], grp = m / kGroupRows;
        const int target = kTopK * (min(a.M, (grp + 1) * kGroupRows) - grp * kGroupRows);
        __threadfence();
        if (atomicAdd(&a.done[ng * ngroups + grp], 1) == target - 1) {
          __threadfence();
          sgrp[atomicAdd(&nsgrp, 1)] = grp;
        }
      }
      __syncthreads();
      for (int i = 0; i < nsgrp; ++i) combine_group<H>(a, ng, sgrp[i]);
    }
    __syncthreads();
  }

  if (tid < 32) tmem_dealloc(tmem_base, kTmemCols);
}

template <bool H, bool CS>
void launch_moe_up_one(const MoePArgs& a, int maxt, cudaStream_t st) {
  constexpr size_t smem = (size_t)3 * (8 * 128 * 16 + 8 * 64 * 16);  // 72 KiB (3 CTAs/SM!)
  static bool attr = false;
  if (!attr) set_smem(k_moe_up_tc5<H, CS>, smem), attr = true;
  launch_pdl(k_moe_up_tc5<H, CS>, dim3(kInterP / 64, maxt), dim3(128), smem, st, true, a);
}

void launch_moe_up_tc5(const MoePArgs& a, int maxt, bool h, bool cs, cudaStream_t st) {
  if (cs) {
    if (h) launch_moe_up_one<true, true>(a, maxt, st);
    else launch_moe_up_one<false, true>(a, maxt, st);
  } else {
    if (h) launch_moe_up_one<true, false>(a, maxt, st);
    else launch_moe_up_one<false, false>(a, maxt, st);
  }
}

template <bool FUSED, bool H, bool CS>
void launch_moe_down_one(const MoePArgs& a, dim3 grid, cudaStream_t st) {
  constexpr size_t smem = (size_t)kP2P * 4 * 64 * 16 + (size_t)3 * 4 * 128 * 16;  // 36 + 24 = 60 KiB (3 CTAs/SM!)
  static bool attr = false;
  if (!attr) set_smem(k_moe_down_tc5<FUSED, H, CS>, smem), attr = true;
  launch_pdl(k_moe_down_tc5<FUSED, H, CS>, grid, dim3(128), smem, st, true, a);
}

void launch_moe_down_tc5(MoePArgs a, int gcb, int maxt, bool fused, bool h, bool cs, cudaStream_t st) {
  a.gcb = gcb;
  const int nbg = (a.ncb + gcb - 1) / gcb;
  const dim3 grid = fused ? dim3(maxt, nbg) : dim3(nbg, maxt);
  if (fused) {
    if (cs) { if (h) launch_moe_down_one<true, true, true>(a, grid, st); else launch_moe_down_one<true, false, true>(a, grid, st); }
    else    { if (h) launch_moe_down_one<true, true, false>(a, grid, st); else launch_moe_down_one<true, false, false>(a, grid, st); }
  } else {
    if (cs) { if (h) launch_moe_down_one<false, true, true>(a, grid, st); else launch_moe_down_one<false, false, true>(a, grid, st); }
    else    { if (h) launch_moe_down_one<false, true, false>(a, grid, st); else launch_moe_down_one<false, false, false>(a, grid, st); }
  }
}

}  // namespace tc5
