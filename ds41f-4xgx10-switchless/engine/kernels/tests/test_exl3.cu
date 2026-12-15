// EXL3 (ExLlamaV3 mul1 trellis) accuracy verification & Jetson Thor benchmark suite.
// Usage: test_exl3 [--ckpt <EXL3_SAFETENSORS_DIR>] [--bench]
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "common/check.h"
#include "kernels/dsk.h"
#include "weights/safetensors.h"

namespace {

template <typename T>
struct Dev {
  T* p = nullptr;
  size_t n = 0;
  Dev() = default;
  explicit Dev(size_t count) : n(count) { CUDA_CHECK(cudaMalloc(&p, count * sizeof(T))); }
  ~Dev() { if (p) cudaFree(p); }
  void h2d(const std::vector<T>& h) { CUDA_CHECK(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); }
  void d2h(std::vector<T>& h) const {
    h.resize(n);
    CUDA_CHECK(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
  }
};

// CPU reference 128-point normalized Walsh-Hadamard transform (exact matches had128_warp)
void cpu_had128(double* v, int len) {
  const double inv = 1.0 / std::sqrt(128.0);
  for (int base = 0; base < len; base += 128) {
    double* x = v + base;
    for (int step = 1; step < 128; step <<= 1) {
      for (int i = 0; i < 128; i += step * 2) {
        for (int j = 0; j < step; ++j) {
          double a = x[i + j], b = x[i + j + step];
          x[i + j] = a + b;
          x[i + j + step] = a - b;
        }
      }
    }
    for (int i = 0; i < 128; ++i) x[i] *= inv;
  }
}

// CPU reference mul1 decode (exact bit-for-bit matches decode_mul1_2)
double cpu_decode_mul1(uint32_t w) {
  uint32_t x = (w & 0xffffu) * 0x83DCD12Du;
  uint32_t bsum = (x & 0xffu) + ((x >> 8) & 0xffu) + ((x >> 16) & 0xffu) + ((x >> 24) & 0xffu);
  uint16_t h_bits = uint16_t(0x6400u + bsum);
  __half h = *reinterpret_cast<const __half*>(&h_bits);
  const uint16_t inv_b = 0x1eeeu, bias_b = 0xc931u;
  __half k_inv = *reinterpret_cast<const __half*>(&inv_b);
  __half k_bias = *reinterpret_cast<const __half*>(&bias_b);
  return double(__half2float(h)) * double(__half2float(k_inv)) + double(__half2float(k_bias));
}

// CPU reference reconstruct of [K/16, N/16, exl3_packed_u16(bpw)] uint16 trellis -> double W [K, N]
std::vector<double> cpu_reconstruct_trellis(const std::vector<uint16_t>& trellis, int K, int N, int bpw) {
  std::vector<double> W((size_t)K * N, 0.0);
  const int k_blks = K / 16, n_blks = N / 16;
  const int k2 = dsk::exl3_k2(bpw);
  const int pu16 = dsk::exl3_packed_u16(bpw);
  const int words = 4 * k2;  // uint32s per 16x16 tile
  const int total_bits = words * 32;
  auto step_end = [k2](int t) -> int {
    return (k2 % 2 == 0) ? (t + 1) * (k2 / 2) : ((t + 1) / 2) * k2 + ((t % 2 == 0) ? (k2 / 2) : 0);
  };
  for (int kb = 0; kb < k_blks; ++kb) {
    for (int nb = 0; nb < n_blks; ++nb) {
      const uint32_t* ptr = reinterpret_cast<const uint32_t*>(
          trellis.data() + ((size_t)kb * n_blks + nb) * pu16);
      // For each lane 0..31 -> 8 consecutive positions (t_offset = lane * 8 + q, q=0..7)
      for (int lane = 0; lane < 32; ++lane) {
        const int g = lane >> 2, t = lane & 3;
        const int ks[8] = {2 * t, 2 * t + 1, 8 + 2 * t, 8 + 2 * t + 1,
                           2 * t, 2 * t + 1, 8 + 2 * t, 8 + 2 * t + 1};
        const int ns[8] = {g, g, g, g, g + 8, g + 8, g + 8, g + 8};
        for (int q = 0; q < 8; ++q) {
          int t_off = lane * 8 + q;
          int b1 = step_end(t_off) + total_bits;
          int b0 = b1 - 16;
          int i0 = b0 / 32;
          int i1 = (b1 - 1) / 32;
          int s0 = (i1 + 1) * 32 - b1;
          uint32_t a = ptr[i0 % words];
          uint32_t b = ptr[i1 % words];
          uint64_t merged = ((uint64_t)a << 32) | (uint64_t)b;
          uint32_t code = uint32_t(merged >> s0) & 0xffffu;
          W[(size_t)(kb * 16 + ks[q]) * N + (nb * 16 + ns[q])] = cpu_decode_mul1(code);
        }
      }
    }
  }
  return W;
}

// CPU reference EXL3 linear: y = H_128(H_128(x * suh) @ W_trellis) * svh
std::vector<double> cpu_exl3_linear(const std::vector<__nv_bfloat16>& x, const std::vector<double>& W_kn,
                                    const std::vector<__half>& suh, const std::vector<__half>& svh,
                                    int M, int K, int N) {
  std::vector<double> y((size_t)M * N, 0.0);
  std::vector<double> xh(K), yh(N);
  for (int m = 0; m < M; ++m) {
    for (int k = 0; k < K; ++k)
      xh[k] = double(__bfloat162float(x[(size_t)m * K + k])) * double(__half2float(suh[k]));
    cpu_had128(xh.data(), K);
    std::fill(yh.begin(), yh.end(), 0.0);
    for (int k = 0; k < K; ++k) {
      double xv = xh[k];
      const double* wp = W_kn.data() + (size_t)k * N;
      for (int n = 0; n < N; ++n) yh[n] += xv * wp[n];
    }
    cpu_had128(yh.data(), N);
    for (int n = 0; n < N; ++n) y[(size_t)m * N + n] = yh[n] * double(__half2float(svh[n]));
  }
  return y;
}

void read_tensor(const dsw::Checkpoint& ck, const std::string& name, std::vector<uint8_t>& out) {
  const auto& t = ck.at(name);
  out.resize(t.bytes);
  int fd = ::open(ck.shards[t.shard].c_str(), O_RDONLY);
  if (fd < 0) { std::perror(ck.shards[t.shard].c_str()); std::exit(1); }
  size_t got = 0;
  while (got < t.bytes) {
    ssize_t r = ::pread(fd, out.data() + got, t.bytes - got, off_t(t.offset + got));
    if (r <= 0) { std::fprintf(stderr, "pread failed for %s\n", name.c_str()); std::exit(1); }
    got += size_t(r);
  }
  ::close(fd);
}

struct RealExl3 {
  std::vector<uint16_t> trellis;
  std::vector<__half> suh, svh;
  int K = 0, N = 0, bpw = 0;
};

RealExl3 load_real_exl3(const dsw::Checkpoint& ck, const std::string& prefix) {
  RealExl3 r;
  const auto& tt = ck.at(prefix + ".trellis");
  r.K = int(tt.shape[0] * 16);
  r.N = int(tt.shape[1] * 16);
  r.bpw = dsk::exl3_bpw_from_dim(tt.shape[2]);
  std::vector<uint8_t> raw;
  read_tensor(ck, prefix + ".trellis", raw);
  r.trellis.resize(raw.size() / 2);
  std::memcpy(r.trellis.data(), raw.data(), raw.size());
  read_tensor(ck, prefix + ".suh", raw);
  r.suh.resize(raw.size() / 2);
  std::memcpy(r.suh.data(), raw.data(), raw.size());
  read_tensor(ck, prefix + ".svh", raw);
  r.svh.resize(raw.size() / 2);
  std::memcpy(r.svh.data(), raw.data(), raw.size());
  return r;
}

int g_fails = 0;

void check_rel(const char* name, const std::vector<float>& got, const std::vector<double>& ref, double tol = 2e-3) {
  double sq = 0, rsq = 0, max_ad = 0;
  size_t nans = 0;
  for (size_t i = 0; i < got.size(); ++i) {
    double a = got[i], b = ref[i];
    if (std::isnan(a) || std::isinf(a)) { ++nans; continue; }
    double d = std::fabs(a - b);
    max_ad = std::max(max_ad, d);
    sq += d * d;
    rsq += b * b;
  }
  double rl2 = std::sqrt(sq / std::max(rsq, 1e-12));
  bool ok = (nans == 0 && rl2 < tol);
  std::printf("[%s] %-38s max_abs=%.4g rel_l2=%.3e nans=%zu\n", ok ? "PASS" : "FAIL", name, max_ad, rl2, nans);
  if (!ok) ++g_fails;
}

void test_one_linear(const char* label, const std::vector<uint16_t>& trellis,
                     const std::vector<__half>& suh, const std::vector<__half>& svh,
                     int K, int N, int bpw, std::mt19937& rng, bool check_prefill) {
  // 1. Check GPU reconstruct (KN & NK) against CPU bit-exact!
  Dev<uint16_t> d_tr(trellis.size()); d_tr.h2d(trellis);
  Dev<__half> d_suh(suh.size()), d_svh(svh.size());
  d_suh.h2d(suh); d_svh.h2d(svh);
  Dev<__half> d_wkn((size_t)K * N), d_wnk((size_t)N * K);
  dsk::exl3_reconstruct(d_tr.p, d_wkn.p, K, N, bpw, false, nullptr);
  dsk::exl3_reconstruct(d_tr.p, d_wnk.p, K, N, bpw, true, nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<__half> h_wkn, h_wnk;
  d_wkn.d2h(h_wkn); d_wnk.d2h(h_wnk);
  auto cpu_w = cpu_reconstruct_trellis(trellis, K, N, bpw);
  double max_wd = 0;
  size_t tr_bad = 0;
  for (int k = 0; k < K; ++k) {
    for (int n = 0; n < N; ++n) {
      double g = __half2float(h_wkn[(size_t)k * N + n]);
      double c = cpu_w[(size_t)k * N + n];
      max_wd = std::max(max_wd, std::fabs(g - c));
      if (*reinterpret_cast<uint16_t*>(&h_wkn[(size_t)k * N + n]) !=
          *reinterpret_cast<uint16_t*>(&h_wnk[(size_t)n * K + k])) ++tr_bad;
    }
  }
  // Check weight distribution in original basis on first 128x128 block
  std::vector<double> w_orig(128 * 128);
  for (int k = 0; k < 128; ++k) {
    for (int n = 0; n < 128; ++n) w_orig[k * 128 + n] = cpu_w[(size_t)k * N + n];
    cpu_had128(&w_orig[k * 128], 128);
    for (int n = 0; n < 128; ++n) w_orig[k * 128 + n] *= __half2float(svh[n]);
  }
  double wsum = 0, wsq = 0;
  for (int n = 0; n < 128; ++n) {
    double col[128];
    for (int k = 0; k < 128; ++k) col[k] = w_orig[k * 128 + n];
    cpu_had128(col, 128);
    for (int k = 0; k < 128; ++k) {
      double v = col[k] * __half2float(suh[k]);
      wsum += v; wsq += v * v;
    }
  }
  double wmean = wsum / (128 * 128), wstd = std::sqrt(wsq / (128 * 128) - wmean * wmean);
  bool rec_ok = (max_wd < 2e-3 && tr_bad == 0 && !std::isnan(wstd) && wstd > 1e-4 && wstd < 10.0);
  std::printf("[%s] %-38s bpw=%d [%dx%d] rec_diff=%.3g tr_bad=%zu w_std=%.4f\n",
              rec_ok ? "PASS" : "FAIL", label, bpw, K, N, max_wd, tr_bad, wstd);
  if (!rec_ok) ++g_fails;

  // 2. Check gemv_exl3 for M=1, M=6, M=16
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
  for (int M : {1, 6, 16}) {
    std::vector<__nv_bfloat16> hx((size_t)M * K);
    for (auto& v : hx) v = __float2bfloat16_rn(dist(rng));
    Dev<__nv_bfloat16> dx(hx.size()); dx.h2d(hx);
    Dev<float> dy((size_t)M * N);
    dsk::gemv_exl3(dx.p, M, d_tr.p, d_suh.p, d_svh.p, N, K, bpw, dy.p, nullptr, nullptr, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> hy; dy.d2h(hy);
    auto ref = cpu_exl3_linear(hx, cpu_w, suh, svh, M, K, N);
    char tag[64];
    std::snprintf(tag, sizeof tag, "%s gemv M=%d", label, M);
    check_rel(tag, hy, ref, 3e-3);
  }

  // 3. Check gemm_exl3_p (prefill tcgen05 FP16) for M=64 (fused tc5) and M=197 (slab tc5)
  if (check_prefill) {
    for (int M : {64, 197}) {
      std::vector<__nv_bfloat16> hx((size_t)M * K);
      for (auto& v : hx) v = __float2bfloat16_rn(dist(rng));
      Dev<__nv_bfloat16> dx(hx.size()); dx.h2d(hx);
      Dev<float> dy((size_t)M * N);
      dsk::gemm_exl3_p(dx.p, M, d_tr.p, d_suh.p, d_svh.p, N, K, bpw, dy.p, nullptr, nullptr, nullptr);
      CUDA_CHECK(cudaDeviceSynchronize());
      std::vector<float> hy; dy.d2h(hy);
      // Check first 8 rows + last 4 rows against CPU FP64
      std::vector<__nv_bfloat16> hx_sub(12 * K);
      std::vector<float> hy_sub(12 * N);
      for (int i = 0; i < 8; ++i) {
        std::memcpy(&hx_sub[i * K], &hx[i * K], K * 2);
        std::memcpy(&hy_sub[i * N], &hy[i * N], N * 4);
      }
      for (int i = 0; i < 4; ++i) {
        int r = M - 4 + i;
        std::memcpy(&hx_sub[(8 + i) * K], &hx[(size_t)r * K], K * 2);
        std::memcpy(&hy_sub[(8 + i) * N], &hy[(size_t)r * N], N * 4);
      }
      auto ref = cpu_exl3_linear(hx_sub, cpu_w, suh, svh, 12, K, N);
      char tag[64];
      std::snprintf(tag, sizeof tag, "%s gemm_p M=%d (tc5)", label, M);
      check_rel(tag, hy_sub, ref, 3e-3);
    }
  }
}

void test_real_moe(const dsw::Checkpoint& ck, int layer, int bpw, std::mt19937& rng) {
  // Load 8 real experts from `layer`, slice to TP=2 (I = 1152 = 9*128, D = 5120)
  const int E = 8, D = 5120, I_full = 2304, I = 1152;
  const size_t pu16 = dsk::exl3_packed_u16(bpw);
  const size_t w13_u16 = (size_t)(D / 16) * (I / 16) * pu16;
  const size_t w2_u16 = (size_t)(I / 16) * (D / 16) * pu16;
  std::vector<uint16_t> hw1(E * w13_u16), hw3(E * w13_u16), hw2(E * w2_u16);
  std::vector<__half> hsu1(E * D), hsv1(E * I), hsu3(E * D), hsv3(E * I), hsu2(E * I), hsv2(E * D);
  std::vector<std::vector<double>> cpu_w1(E), cpu_w3(E), cpu_w2(E);

  for (int e = 0; e < E; ++e) {
    char p1[128], p3[128], p2[128];
    std::snprintf(p1, sizeof p1, "layers.%d.ffn.experts.%d.w1", layer, e);
    std::snprintf(p3, sizeof p3, "layers.%d.ffn.experts.%d.w3", layer, e);
    std::snprintf(p2, sizeof p2, "layers.%d.ffn.experts.%d.w2", layer, e);
    auto r1 = load_real_exl3(ck, p1);
    auto r3 = load_real_exl3(ck, p3);
    auto r2 = load_real_exl3(ck, p2);
    // Slice rank 0 of TP=2: w1/w3 dim1 [0..I/16), svh [0..I); w2 dim0 [0..I/16), suh [0..I)
    std::vector<uint16_t> t1(w13_u16), t3(w13_u16), t2(w2_u16);
    for (int kb = 0; kb < D / 16; ++kb) {
      std::memcpy(&t1[(size_t)kb * (I / 16) * pu16],
                  &r1.trellis[(size_t)kb * (I_full / 16) * pu16], (size_t)(I / 16) * pu16 * 2);
      std::memcpy(&t3[(size_t)kb * (I / 16) * pu16],
                  &r3.trellis[(size_t)kb * (I_full / 16) * pu16], (size_t)(I / 16) * pu16 * 2);
    }
    std::memcpy(t2.data(), r2.trellis.data(), w2_u16 * 2);
    std::memcpy(&hw1[e * w13_u16], t1.data(), w13_u16 * 2);
    std::memcpy(&hw3[e * w13_u16], t3.data(), w13_u16 * 2);
    std::memcpy(&hw2[e * w2_u16], t2.data(), w2_u16 * 2);
    std::memcpy(&hsu1[e * D], r1.suh.data(), D * 2);
    std::memcpy(&hsv1[e * I], r1.svh.data(), I * 2);
    std::memcpy(&hsu3[e * D], r3.suh.data(), D * 2);
    std::memcpy(&hsv3[e * I], r3.svh.data(), I * 2);
    std::memcpy(&hsu2[e * I], r2.suh.data(), I * 2);
    std::memcpy(&hsv2[e * D], r2.svh.data(), D * 2);
    cpu_w1[e] = cpu_reconstruct_trellis(t1, D, I, bpw);
    cpu_w3[e] = cpu_reconstruct_trellis(t3, D, I, bpw);
    cpu_w2[e] = cpu_reconstruct_trellis(t2, I, D, bpw);
  }

  Dev<uint16_t> dw1(hw1.size()), dw3(hw3.size()), dw2(hw2.size());
  dw1.h2d(hw1); dw3.h2d(hw3); dw2.h2d(hw2);
  Dev<__half> dsu1(hsu1.size()), dsv1(hsv1.size()), dsu3(hsu3.size()), dsv3(hsv3.size()), dsu2(hsu2.size()), dsv2(hsv2.size());
  dsu1.h2d(hsu1); dsv1.h2d(hsv1); dsu3.h2d(hsu3); dsv3.h2d(hsv3); dsu2.h2d(hsu2); dsv2.h2d(hsv2);
  dsk::Exl3MoeWeights mw{dw1.p, dw3.p, dw2.p, dsu1.p, dsv1.p, dsu3.p, dsv3.p, dsu2.p, dsv2.p};
  Dev<uint8_t> ws(dsk::moe_exl3_workspace_bytes(D, I));

  std::uniform_real_distribution<float> dist(-0.3f, 0.3f);
  for (int M : {1, 6, 12}) {
    std::vector<__nv_bfloat16> hx(M * D);
    for (auto& v : hx) v = __float2bfloat16_rn(dist(rng));
    std::vector<int> hidx(M * 6);
    std::vector<float> hwts(M * 6);
    for (int m = 0; m < M; ++m) {
      std::vector<int> perm(E);
      for (int e = 0; e < E; ++e) perm[e] = e;
      std::shuffle(perm.begin(), perm.end(), rng);
      for (int k = 0; k < 6; ++k) { hidx[m * 6 + k] = perm[k]; hwts[m * 6 + k] = 0.1f + 0.05f * k; }
    }
    Dev<__nv_bfloat16> dx(hx.size()); dx.h2d(hx);
    Dev<int> didx(hidx.size()); didx.h2d(hidx);
    Dev<float> dwts(hwts.size()); dwts.h2d(hwts);
    Dev<float> dy(M * D);
    dsk::moe_exl3(dx.p, M, didx.p, dwts.p, mw, D, I, bpw, ws.p, dy.p, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> hy; dy.d2h(hy);

    // CPU reference
    std::vector<double> ref(M * D, 0.0);
    for (int m = 0; m < M; ++m) {
      std::vector<__nv_bfloat16> x1(hx.begin() + m * D, hx.begin() + (m + 1) * D);
      for (int k = 0; k < 6; ++k) {
        int e = hidx[m * 6 + k];
        double rw = hwts[m * 6 + k];
        std::vector<__half> s1(hsu1.begin() + e * D, hsu1.begin() + (e + 1) * D);
        std::vector<__half> v1(hsv1.begin() + e * I, hsv1.begin() + (e + 1) * I);
        std::vector<__half> s3(hsu3.begin() + e * D, hsu3.begin() + (e + 1) * D);
        std::vector<__half> v3(hsv3.begin() + e * I, hsv3.begin() + (e + 1) * I);
        std::vector<__half> s2(hsu2.begin() + e * I, hsu2.begin() + (e + 1) * I);
        std::vector<__half> v2(hsv2.begin() + e * D, hsv2.begin() + (e + 1) * D);
        auto g = cpu_exl3_linear(x1, cpu_w1[e], s1, v1, 1, D, I);
        auto u = cpu_exl3_linear(x1, cpu_w3[e], s3, v3, 1, D, I);
        std::vector<double> hh(I);
        for (int i = 0; i < I; ++i) {
          double silu = g[i] / (1.0 + std::exp(-g[i]));
          hh[i] = rw * silu * u[i] * double(__half2float(s2[i]));
        }
        cpu_had128(hh.data(), I);
        std::vector<double> yh(D, 0.0);
        for (int i = 0; i < I; ++i) {
          const double* wp = cpu_w2[e].data() + (size_t)i * D;
          for (int d = 0; d < D; ++d) yh[d] += hh[i] * wp[d];
        }
        cpu_had128(yh.data(), D);
        for (int d = 0; d < D; ++d) ref[m * D + d] += yh[d] * double(__half2float(v2[d]));
      }
    }
    char tag[64];
    std::snprintf(tag, sizeof tag, "moe_exl3 L%d (%dbpw TP2) M=%d", layer, bpw, M);
    check_rel(tag, hy, ref, 4e-3);
  }

  // Also verify fused moe_exl3_prefill (tcgen05 FP16) for M=257 with skewed counts hitting 128, 64, and 32-row tiles,
  // testing BOTH single-shot and phased 4-column-group execution against moe_exl3 (verified vs FP64)!
  {
    const int M = 257;
    std::vector<__nv_bfloat16> hx((size_t)M * D);
    for (auto& v : hx) v = __float2bfloat16_rn(dist(rng));
    std::vector<int> hidx(M * 6);
    std::vector<float> hwts(M * 6);
    // Skew routing so expert 0 gets >128 picks (tiles128 + tail), experts 1..5 get 65..128/33..64, experts 6..7 get <=32
    for (int m = 0; m < M; ++m) {
      int chosen[6];
      if (m < 180) {
        chosen[0] = 0; chosen[1] = 1; chosen[2] = 2; chosen[3] = 3;
        chosen[4] = (m < 48) ? 4 : 5;
        chosen[5] = (m < 20) ? 6 : 7;
      } else {
        chosen[0] = 0; chosen[1] = 1; chosen[2] = 2; chosen[3] = 3;
        chosen[4] = 4; chosen[5] = 5;
      }
      for (int k = 0; k < 6; ++k) { hidx[m * 6 + k] = chosen[k]; hwts[m * 6 + k] = 0.1f + 0.05f * k; }
    }
    Dev<__nv_bfloat16> dx(hx.size()); dx.h2d(hx);
    Dev<int> didx(hidx.size()); didx.h2d(hidx);
    Dev<float> dwts(hwts.size()); dwts.h2d(hwts);
    Dev<float> dy_pf((size_t)M * D), dy_ph((size_t)M * D), dy_ref((size_t)M * D);
    Dev<uint8_t> ws_pf(dsk::moe_exl3_prefill_workspace_bytes(M, E, D, I));

    dsk::moe_exl3_prefill(dx.p, M, didx.p, dwts.p, E, mw, D, I, bpw, ws_pf.p, dy_pf.p, nullptr);
    // Phased 4-column-group path (identical to prefill.cu ffn_p!)
    {
      dsk::MoeExl3PCfg mc;
      mc.phases = 1 | 4;
      dsk::moe_exl3_prefill(dx.p, M, didx.p, dwts.p, E, mw, D, I, bpw, ws_pf.p, nullptr, nullptr, mc);
      for (int c = 0; c < 4; ++c) {
        mc.phases = 8; mc.col0 = c * (D / 4); mc.cols = D / 4;
        dsk::moe_exl3_prefill(dx.p, M, didx.p, dwts.p, E, mw, D, I, bpw, ws_pf.p, nullptr, nullptr, mc);
      }
      mc.phases = 16; mc.col0 = 0; mc.cols = 0;
      dsk::moe_exl3_prefill(dx.p, M, didx.p, dwts.p, E, mw, D, I, bpw, ws_pf.p, dy_ph.p, nullptr, mc);
    }
    for (int m0 = 0; m0 < M; m0 += 16) {
      int mc = std::min(16, M - m0);
      dsk::moe_exl3(dx.p + (size_t)m0 * D, mc, didx.p + m0 * 6, dwts.p + m0 * 6, mw, D, I, bpw, ws.p,
                    dy_ref.p + (size_t)m0 * D, nullptr);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> h_pf, h_ph, h_ref;
    dy_pf.d2h(h_pf); dy_ph.d2h(h_ph); dy_ref.d2h(h_ref);
    std::vector<double> d_ref(h_ref.begin(), h_ref.end());
    char tag[64];
    std::snprintf(tag, sizeof tag, "moe_exl3_pf L%d (%dbpw) M=257", layer, bpw);
    check_rel(tag, h_pf, d_ref, 5e-3);
    std::snprintf(tag, sizeof tag, "moe_exl3_ph L%d (%dbpw) M=257", layer, bpw);
    check_rel(tag, h_ph, d_ref, 5e-3);
  }
}

void bench_exl3() {
  std::printf("\n=== EXL3 Jetson Thor sm_110a Benchmarks (TP=2 shapes, cold L2) ===\n");
  Dev<uint8_t> flush_buf(64ull << 20);
  auto bench_us = [&](auto fn, int iters = 20) -> double {
    for (int i = 0; i < 3; ++i) fn();
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> ms(iters);
    cudaEvent_t a, b;
    CUDA_CHECK(cudaEventCreate(&a)); CUDA_CHECK(cudaEventCreate(&b));
    for (int i = 0; i < iters; ++i) {
      CUDA_CHECK(cudaMemsetAsync(flush_buf.p, i, flush_buf.n));
      CUDA_CHECK(cudaEventRecord(a));
      fn();
      CUDA_CHECK(cudaEventRecord(b));
      CUDA_CHECK(cudaEventSynchronize(b));
      CUDA_CHECK(cudaEventElapsedTime(&ms[i], a, b));
    }
    CUDA_CHECK(cudaEventDestroy(a)); CUDA_CHECK(cudaEventDestroy(b));
    std::sort(ms.begin(), ms.end());
    return ms[iters / 2] * 1000.0;
  };

  struct Shape { const char* name; int K, N, bpw; };
  Shape shapes[] = {
      {"wq_a (TP=2)", 5120, 640, 5},
      {"wkv (TP=2)", 5120, 256, 5},
      {"wq_b (TP=2)", 1280, 16384, 5},
      {"wo_b (TP=2)", 4096, 5120, 5},
      {"sh_w1 (TP=2)", 5120, 1152, 5},
      {"head (TP=2)", 5120, 64640, 6},
  };
  for (auto& s : shapes) {
    size_t tr_u16 = (size_t)(s.K / 16) * (s.N / 16) * (16 * s.bpw);
    size_t bytes = tr_u16 * 2;
    Dev<uint16_t> dtr(tr_u16); CUDA_CHECK(cudaMemset(dtr.p, 0x55, bytes));
    Dev<__half> dsu(s.K), dsv(s.N), dxh(16 * s.K);
    CUDA_CHECK(cudaMemset(dsu.p, 0x3C, s.K * 2)); CUDA_CHECK(cudaMemset(dsv.p, 0x3C, s.N * 2));
    Dev<__nv_bfloat16> dx(16 * s.K), dy(16 * s.N);
    CUDA_CHECK(cudaMemset(dx.p, 0x3C, 16 * s.K * 2));
    for (int M : {1, 6}) {
      double us = bench_us([&] {
        dsk::gemv_exl3(dx.p, M, dtr.p, dsu.p, dsv.p, s.N, s.K, s.bpw, nullptr, dy.p, dxh.p, nullptr);
      });
      std::printf("  %-18s %dbpw M=%-2d  %7.2f us  (%5.1f GB/s, %.1f MB)\n",
                  s.name, s.bpw, M, us, bytes / (us * 1e3), bytes / 1e6);
    }
  }

  // Grouped 4x wo_a (TP=2: 4 x [4096 -> 1024], 5bpw) and fused shared_ffn (5120 <-> 1152, 5bpw)
  {
    const int G = 4, K = 4096, N = 1024, bpw = 5;
    size_t tr_u16 = (size_t)(K / 16) * (N / 16) * (16 * bpw);
    size_t bytes = G * tr_u16 * 2;
    Dev<uint16_t> dtr(G * tr_u16); CUDA_CHECK(cudaMemset(dtr.p, 0x55, bytes));
    Dev<__half> dsu(G * K), dsv(G * N), dxh(16 * G * K);
    Dev<__nv_bfloat16> dx(16 * G * K), dy(16 * G * N);
    dsk::Exl3GemvGroup grps[4];
    for (int g = 0; g < G; ++g)
      grps[g] = {dx.p + g * K, dtr.p + g * tr_u16, dsu.p + g * K, dsv.p + g * N, nullptr, dy.p + g * N};
    for (int M : {1, 6}) {
      double us = bench_us([&] { dsk::gemv_exl3_grouped(grps, G, M, N, K, bpw, dxh.p, nullptr, G * K, G * N); });
      std::printf("  %-18s %dbpw M=%-2d  %7.2f us  (%5.1f GB/s, %.1f MB)\n",
                  "wo_a 4xgrp (TP=2)", bpw, M, us, bytes / (us * 1e3), bytes / 1e6);
    }
  }
  {
    const int D = 5120, I = 1152, bpw = 5;
    size_t w13_u16 = (size_t)(D / 16) * (I / 16) * (16 * bpw);
    size_t w2_u16 = (size_t)(I / 16) * (D / 16) * (16 * bpw);
    size_t bytes = (2 * w13_u16 + w2_u16) * 2;
    Dev<uint16_t> dw1(w13_u16), dw3(w13_u16), dw2(w2_u16);
    Dev<__half> dsu1(D), dsv1(I), dsu3(D), dsv3(I), dsu2(I), dsv2(D), dxh(16 * (2 * D + I));
    Dev<__nv_bfloat16> dx(16 * D); Dev<float> dy(16 * D);
    for (int M : {1, 6}) {
      double us = bench_us([&] {
        dsk::gemv_exl3_shared_ffn(dx.p, M, dw1.p, dsu1.p, dsv1.p, bpw, dw3.p, dsu3.p, dsv3.p, bpw,
                                  dw2.p, dsu2.p, dsv2.p, bpw, D, I, dxh.p, dy.p, nullptr, false);
      });
      std::printf("  %-18s %dbpw M=%-2d  %7.2f us  (%5.1f GB/s, %.1f MB)\n",
                  "sh_ffn fused (TP2)", bpw, M, us, bytes / (us * 1e3), bytes / 1e6);
    }
  }

  // MoE TP=2 (I=1152, D=5120) at bpw=3 and bpw=2, M=1 (6 experts) and M=6 (36 experts)
  for (int bpw : {3, 2}) {
    const int E = 48, D = 5120, I = 1152;
    size_t w13_u16 = (size_t)(D / 16) * (I / 16) * (16 * bpw);
    size_t w2_u16 = (size_t)(I / 16) * (D / 16) * (16 * bpw);
    Dev<uint16_t> dw1(E * w13_u16), dw3(E * w13_u16), dw2(E * w2_u16);
    Dev<__half> dsu1(E * D), dsv1(E * I), dsu3(E * D), dsv3(E * I), dsu2(E * I), dsv2(E * D);
    CUDA_CHECK(cudaMemset(dw1.p, 0x33, E * w13_u16 * 2));
    CUDA_CHECK(cudaMemset(dw3.p, 0x33, E * w13_u16 * 2));
    CUDA_CHECK(cudaMemset(dw2.p, 0x33, E * w2_u16 * 2));
    dsk::Exl3MoeWeights mw{dw1.p, dw3.p, dw2.p, dsu1.p, dsv1.p, dsu3.p, dsv3.p, dsu2.p, dsv2.p};
    Dev<uint8_t> ws(dsk::moe_exl3_workspace_bytes(D, I));
    Dev<__nv_bfloat16> dx(8 * D); Dev<float> dy(8 * D);
    for (int M : {1, 6}) {
      std::vector<int> hidx(M * 6); std::vector<float> hwts(M * 6, 1.f / 6.f);
      for (int i = 0; i < M * 6; ++i) hidx[i] = i % E;
      Dev<int> didx(M * 6); didx.h2d(hidx);
      Dev<float> dwts(M * 6); dwts.h2d(hwts);
      double us = bench_us([&] {
        dsk::moe_exl3(dx.p, M, didx.p, dwts.p, mw, D, I, bpw, ws.p, dy.p, nullptr);
      });
      size_t active_bytes = (size_t)(M * 6) * (2 * w13_u16 + w2_u16) * 2;
      std::printf("  moe (TP=2, %2d exp) %dbpw M=%-2d  %7.2f us  (%5.1f GB/s, %.1f MB)\n",
                  M * 6, bpw, M, us, active_bytes / (us * 1e3), active_bytes / 1e6);
    }
  }

  // Prefill gemm_exl3_p (fused in-SMEM dequant -> tcgen05 FP16) at M=2048 & M=4096
  for (int M : {2048, 4096}) {
    for (auto [name, K, N, bpw] : std::vector<std::tuple<const char*, int, int, int>>{
             {"pf wo_b (TP=2)", 4096, 5120, 5}, {"pf wq_b (TP=2)", 1280, 16384, 5},
             {"pf wo_a1 (TP=2)", 4096, 1024, 5}, {"pf sh_w1 (TP=2)", 5120, 1152, 5}}) {
      size_t tr_u16 = (size_t)(K / 16) * (N / 16) * (16 * bpw);
      Dev<uint16_t> dtr(tr_u16); Dev<__half> dsu(K), dsv(N);
      Dev<__nv_bfloat16> dx((size_t)M * K), dy((size_t)M * N);
      double us = bench_us([&] {
        dsk::gemm_exl3_p(dx.p, M, dtr.p, dsu.p, dsv.p, N, K, bpw, nullptr, dy.p, nullptr, nullptr);
      }, 10);
      double gflop = 2.0 * M * N * K / 1e9;
      std::printf("  %-18s %dbpw M=%-4d %7.1f us  (%5.1f TFLOPS fused tc5)\n",
                  name, bpw, M, us, gflop / (us * 1e-3));
    }
  }

  // Full 384-expert TP=2 (I=1152, D=5120, 3bpw & 2bpw) moe_exl3_prefill at M=2048 & M=4096
  for (int bpw : {3, 2}) {
    const int E = 384, D = 5120, I = 1152;
    size_t w13_u16 = (size_t)(D / 16) * (I / 16) * (16 * bpw);
    size_t w2_u16 = (size_t)(I / 16) * (D / 16) * (16 * bpw);
    Dev<uint16_t> dw1(E * w13_u16), dw3(E * w13_u16), dw2(E * w2_u16);
    Dev<__half> dsu1(E * D), dsv1(E * I), dsu3(E * D), dsv3(E * I), dsu2(E * I), dsv2(E * D);
    CUDA_CHECK(cudaMemset(dw1.p, 0x33, E * w13_u16 * 2));
    CUDA_CHECK(cudaMemset(dw3.p, 0x33, E * w13_u16 * 2));
    CUDA_CHECK(cudaMemset(dw2.p, 0x33, E * w2_u16 * 2));
    dsk::Exl3MoeWeights mw{dw1.p, dw3.p, dw2.p, dsu1.p, dsv1.p, dsu3.p, dsv3.p, dsu2.p, dsv2.p};
    for (int M : {2048, 4096}) {
      Dev<__nv_bfloat16> dx((size_t)M * D); Dev<float> dy((size_t)M * D);
      Dev<uint8_t> ws(dsk::moe_exl3_prefill_workspace_bytes(M, E, D, I));
      std::mt19937 r2(42);
      std::vector<int> hidx(M * 6); std::vector<float> hwts(M * 6, 1.f / 6.f);
      for (int m = 0; m < M; ++m)
        for (int k = 0; k < 6; ++k) hidx[m * 6 + k] = (int)(r2() % E);
      Dev<int> didx(M * 6); didx.h2d(hidx);
      Dev<float> dwts(M * 6); dwts.h2d(hwts);
      double us = bench_us([&] {
        dsk::moe_exl3_prefill(dx.p, M, didx.p, dwts.p, E, mw, D, I, bpw, ws.p, dy.p, nullptr);
      }, 6);
      double us_p1 = bench_us([&] {
        dsk::MoeExl3PCfg c; c.phases = 1;
        dsk::moe_exl3_prefill(dx.p, M, didx.p, dwts.p, E, mw, D, I, bpw, ws.p, dy.p, nullptr, c);
      }, 4);
      double us_p4 = bench_us([&] {
        dsk::MoeExl3PCfg c; c.phases = 4;
        dsk::moe_exl3_prefill(dx.p, M, didx.p, dwts.p, E, mw, D, I, bpw, ws.p, dy.p, nullptr, c);
      }, 4);
      double us_p8 = bench_us([&] {
        dsk::MoeExl3PCfg c; c.phases = 8;
        dsk::moe_exl3_prefill(dx.p, M, didx.p, dwts.p, E, mw, D, I, bpw, ws.p, dy.p, nullptr, c);
      }, 4);
      double us_p16 = bench_us([&] {
        dsk::MoeExl3PCfg c; c.phases = 16;
        dsk::moe_exl3_prefill(dx.p, M, didx.p, dwts.p, E, mw, D, I, bpw, ws.p, dy.p, nullptr, c);
      }, 4);
      double gflop = 3.0 * 2.0 * (double)M * 6.0 * D * I / 1e9;
      std::printf("  moe_pf 384E TP=2   %dbpw M=%-4d %7.1f us  (%5.1f TFLOPS, %.1f ms/layer -> %.0f tok/s 20L CED) [p1=%.1f up=%.1f dn=%.1f cb=%.1f ms]\n",
                  bpw, M, us, gflop / (us * 1e-3), us / 1e3, M / (20.0 * us * 1e-6),
                  us_p1 / 1e3, us_p4 / 1e3, us_p8 / 1e3, us_p16 / 1e3);
    }
  }
}

void test_exl3_helpers(std::mt19937& rng) {
  std::uniform_int_distribution<int> u16d(0, 65535);
  std::normal_distribution<float> nd(0.0f, 0.5f);
  // 1. exl3_dequant_bf16 (indexer.wk shape: K=512, N=128, bpw=8)
  {
    const int K = 512, N = 128, bpw = 8, M = 4;
    std::vector<uint16_t> tr((size_t)(K / 16) * (N / 16) * (16 * bpw));
    for (auto& v : tr) v = uint16_t(u16d(rng));
    std::vector<__half> suh(K), svh(N);
    for (auto& v : suh) v = __float2half(nd(rng) < 0 ? -0.25f : 0.25f);
    for (auto& v : svh) v = __float2half(nd(rng) < 0 ? -0.5f : 0.5f);
    std::vector<__nv_bfloat16> x(M * K);
    for (auto& v : x) v = __float2bfloat16_rn(nd(rng));
    auto W_kn = cpu_reconstruct_trellis(tr, K, N, bpw);
    auto ref = cpu_exl3_linear(x, W_kn, suh, svh, M, K, N);

    Dev<uint16_t> d_tr(tr.size()); d_tr.h2d(tr);
    Dev<__half> d_suh(K), d_svh(N); d_suh.h2d(suh); d_svh.h2d(svh);
    Dev<__nv_bfloat16> d_w(N * K);
    dsk::exl3_dequant_bf16(d_tr.p, d_suh.p, d_svh.p, N, K, bpw, d_w.p, 0);
    std::vector<__nv_bfloat16> hw; d_w.d2h(hw);
    double num = 0, den = 0;
    for (int m = 0; m < M; ++m)
      for (int n = 0; n < N; ++n) {
        double got = 0;
        for (int k = 0; k < K; ++k)
          got += double(__bfloat162float(x[m * K + k])) * double(__bfloat162float(hw[n * K + k]));
        double diff = got - ref[m * N + n];
        num += diff * diff;
        den += ref[m * N + n] * ref[m * N + n];
      }
    double rel = std::sqrt(num / std::max(den, 1e-30));
    bool ok = rel < 2e-2;
    if (!ok) ++g_fails;
    std::printf("[%-26s] rel_l2=%.3e  %s\n", "exl3_dequant_bf16", rel, ok ? "PASS" : "FAIL");
  }
  // 2. fp8_to_bf16 roundtrip via act_quant
  {
    const int M = 8, K = 512;
    std::vector<__nv_bfloat16> x(M * K);
    for (auto& v : x) v = __float2bfloat16_rn(nd(rng));
    Dev<__nv_bfloat16> d_x(M * K), d_out(M * K); d_x.h2d(x);
    Dev<uint8_t> d_q(M * K), d_s(M * K / 32);
    dsk::act_quant(d_x.p, M, K, d_q.p, d_s.p, 0);
    dsk::fp8_to_bf16(d_q.p, d_s.p, M, K, d_out.p, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<__nv_bfloat16> ho; d_out.d2h(ho);
    double num = 0, den = 0;
    for (int i = 0; i < M * K; ++i) {
      double a = __bfloat162float(x[i]), b = __bfloat162float(ho[i]);
      num += (a - b) * (a - b);
      den += a * a;
    }
    double rel = std::sqrt(num / std::max(den, 1e-30));
    bool ok = rel < 0.1;
    if (!ok) ++g_fails;
    std::printf("[%-26s] rel_l2=%.3e  %s\n", "fp8_to_bf16", rel, ok ? "PASS" : "FAIL");
  }
  // 3. swiglu_bf16, add_f32_inplace, f16_to_bf16, mul_f32
  {
    const int N = 1024;
    std::vector<__nv_bfloat16> g(N), u(N), o(N);
    for (int i = 0; i < N; ++i) g[i] = __float2bfloat16_rn(nd(rng)), u[i] = __float2bfloat16_rn(nd(rng));
    Dev<__nv_bfloat16> d_g(N), d_u(N), d_o(N); d_g.h2d(g); d_u.h2d(u);
    dsk::swiglu_bf16(d_g.p, d_u.p, d_o.p, N, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    d_o.d2h(o);
    double err = 0;
    for (int i = 0; i < N; ++i) {
      float gv = __bfloat162float(g[i]), uv = __bfloat162float(u[i]);
      float ref = __bfloat162float(__float2bfloat16_rn((gv / (1.f + std::exp(-gv))) * uv));
      err = std::max(err, (double)std::fabs(__bfloat162float(o[i]) - ref));
    }
    bool ok = err < 1e-2;
    if (!ok) ++g_fails;
    std::printf("[%-26s] max_err=%.3e  %s\n", "swiglu_bf16", err, ok ? "PASS" : "FAIL");
  }
  // 4. Strided gemv_exl3 & gemm_exl3_p (ld_x > K, ld_y > N)
  {
    const int M = 4, K = 256, N = 128, LDX = 512, LDY = 256, bpw = 5;
    std::vector<uint16_t> tr((size_t)(K / 16) * (N / 16) * (16 * bpw));
    for (auto& v : tr) v = uint16_t(u16d(rng));
    std::vector<__half> suh(K), svh(N);
    for (auto& v : suh) v = __float2half(0.25f);
    for (auto& v : svh) v = __float2half(0.5f);
    std::vector<__nv_bfloat16> x_full(M * LDX), x_sub(M * K);
    for (int m = 0; m < M; ++m)
      for (int c = 0; c < LDX; ++c) {
        __nv_bfloat16 v = __float2bfloat16_rn(nd(rng));
        x_full[m * LDX + c] = v;
        if (c >= K && c < 2 * K) x_sub[m * K + (c - K)] = v;
      }
    Dev<uint16_t> d_tr(tr.size()); d_tr.h2d(tr);
    Dev<__half> d_suh(K), d_svh(N); d_suh.h2d(suh); d_svh.h2d(svh);
    Dev<__nv_bfloat16> d_xf(M * LDX), d_xs(M * K), d_yf(M * LDY), d_ys(M * N), d_yp(M * LDY);
    d_xf.h2d(x_full); d_xs.h2d(x_sub);
    dsk::gemv_exl3(d_xs.p, M, d_tr.p, d_suh.p, d_svh.p, N, K, bpw, nullptr, d_ys.p, nullptr, 0);
    dsk::gemv_exl3(d_xf.p + K, M, d_tr.p, d_suh.p, d_svh.p, N, K, bpw, nullptr, d_yf.p + N, nullptr, 0, LDX, LDY);
    dsk::gemm_exl3_p(d_xf.p + K, M, d_tr.p, d_suh.p, d_svh.p, N, K, bpw, nullptr, d_yp.p + N, nullptr, 0, LDX, LDY);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<__nv_bfloat16> hys, hyf, hyp; d_ys.d2h(hys); d_yf.d2h(hyf); d_yp.d2h(hyp);
    double e_gemv = 0, e_gemm = 0;
    for (int m = 0; m < M; ++m)
      for (int n = 0; n < N; ++n) {
        float r = __bfloat162float(hys[m * N + n]);
        e_gemv = std::max(e_gemv, (double)std::fabs(__bfloat162float(hyf[m * LDY + N + n]) - r));
        e_gemm = std::max(e_gemm, (double)std::fabs(__bfloat162float(hyp[m * LDY + N + n]) - r));
      }
    bool ok = (e_gemv == 0.0 && e_gemm < 2e-2);
    if (!ok) ++g_fails;
    std::printf("[%-26s] gemv_diff=%.3e gemm_diff=%.3e  %s\n", "strided_exl3_ld", e_gemv, e_gemm, ok ? "PASS" : "FAIL");
  }
  // 5. Grouped Split-K gemv_exl3_grouped (4 groups) + fused gemv_exl3_shared_ffn vs single gemv_exl3
  {
    const int M = 4, K = 2048, N = 256, G = 4, bpw = 5;
    const size_t tu = (size_t)(K / 16) * (N / 16) * (16 * bpw);
    std::vector<uint16_t> tr(G * tu); for (auto& v : tr) v = uint16_t(u16d(rng));
    std::vector<__half> su(G * K), sv(G * N);
    for (auto& v : su) v = __float2half(nd(rng) < 0 ? -0.25f : 0.25f);
    for (auto& v : sv) v = __float2half(nd(rng) < 0 ? -0.5f : 0.5f);
    std::vector<__nv_bfloat16> x(M * G * K);
    for (auto& v : x) v = __float2bfloat16_rn(nd(rng));
    Dev<uint16_t> dtr(tr.size()); dtr.h2d(tr);
    Dev<__half> dsu(su.size()), dsv(sv.size()), dxh(G * M * K); dsu.h2d(su); dsv.h2d(sv);
    Dev<__nv_bfloat16> dx(x.size()), dy_grp(M * G * N), dy_ref(M * G * N); dx.h2d(x);
    dsk::Exl3GemvGroup grps[4];
    for (int g = 0; g < G; ++g) {
      grps[g] = {dx.p + g * K, dtr.p + g * tu, dsu.p + g * K, dsv.p + g * N, nullptr, dy_grp.p + g * N};
      dsk::gemv_exl3(dx.p + g * K, M, dtr.p + g * tu, dsu.p + g * K, dsv.p + g * N, N, K, bpw, nullptr,
                     dy_ref.p + g * N, dxh.p, 0, G * K, G * N);
    }
    dsk::gemv_exl3_grouped(grps, G, M, N, K, bpw, dxh.p, 0, G * K, G * N);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<__nv_bfloat16> hg, hr; dy_grp.d2h(hg); dy_ref.d2h(hr);
    double diff = 0;
    for (size_t i = 0; i < hg.size(); ++i) diff = std::max(diff, (double)std::fabs(__bfloat162float(hg[i]) - __bfloat162float(hr[i])));
    bool ok = diff <= 1e-2;
    if (!ok) ++g_fails;
    std::printf("[%-26s] max_diff=%.3e  %s\n", "gemv_exl3_grouped_sk", diff, ok ? "PASS" : "FAIL");
  }
  {
    const int M = 3, D = 2048, I = 512, bpw = 4;
    const size_t u13 = (size_t)(D / 16) * (I / 16) * (16 * bpw);
    const size_t u2 = (size_t)(I / 16) * (D / 16) * (16 * bpw);
    std::vector<uint16_t> w1(u13), w3(u13), w2(u2);
    for (auto& v : w1) v = uint16_t(u16d(rng));
    for (auto& v : w3) v = uint16_t(u16d(rng));
    for (auto& v : w2) v = uint16_t(u16d(rng));
    std::vector<__half> su1(D), sv1(I), su3(D), sv3(I), su2(I), sv2(D);
    for (auto* vec : {&su1, &sv1, &su3, &sv3, &su2, &sv2})
      for (auto& v : *vec) v = __float2half(nd(rng) < 0 ? -0.25f : 0.25f);
    std::vector<__nv_bfloat16> x(M * D); for (auto& v : x) v = __float2bfloat16_rn(nd(rng));
    Dev<uint16_t> dw1(u13), dw3(u13), dw2(u2); dw1.h2d(w1); dw3.h2d(w3); dw2.h2d(w2);
    Dev<__half> dsu1(D), dsv1(I), dsu3(D), dsv3(I), dsu2(I), dsv2(D), dxh(M * (2 * D + I));
    dsu1.h2d(su1); dsv1.h2d(sv1); dsu3.h2d(su3); dsv3.h2d(sv3); dsu2.h2d(su2); dsv2.h2d(sv2);
    Dev<__nv_bfloat16> dx(M * D), du1(M * I), du3(M * I); dx.h2d(x);
    Dev<float> dy_fused(M * D), dy_ref(M * D);
    std::vector<float> init_y(M * D, 0.25f); dy_fused.h2d(init_y); dy_ref.h2d(init_y);
    dsk::gemv_exl3(dx.p, M, dw1.p, dsu1.p, dsv1.p, I, D, bpw, nullptr, du1.p, dxh.p, 0);
    dsk::gemv_exl3(dx.p, M, dw3.p, dsu3.p, dsv3.p, I, D, bpw, nullptr, du3.p, dxh.p, 0);
    dsk::swiglu_bf16(du1.p, du3.p, du1.p, (size_t)M * I, 0);
    dsk::gemv_exl3(du1.p, M, dw2.p, dsu2.p, dsv2.p, D, I, bpw, dy_ref.p, nullptr, dxh.p, 0, I, D, true);
    dsk::gemv_exl3_shared_ffn(dx.p, M, dw1.p, dsu1.p, dsv1.p, bpw, dw3.p, dsu3.p, dsv3.p, bpw,
                              dw2.p, dsu2.p, dsv2.p, bpw, D, I, dxh.p, dy_fused.p, 0, true);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> hf, hr; dy_fused.d2h(hf); dy_ref.d2h(hr);
    double num = 0, den = 0;
    for (size_t i = 0; i < hf.size(); ++i) { double d = hf[i] - hr[i]; num += d * d; den += hr[i] * hr[i]; }
    double rel = std::sqrt(num / std::max(den, 1e-30));
    bool ok = rel < 2e-2;
    if (!ok) ++g_fails;
    std::printf("[%-26s] rel_l2=%.3e  %s\n", "gemv_exl3_shared_ffn", rel, ok ? "PASS" : "FAIL");
  }
  // 6. gemm_bf16_p with BF16 output (yb != nullptr, yf == nullptr; used for 1214 unquantized engram.wkv)
  {
    const int M = 73, N = 512, K = 512;
    std::vector<__nv_bfloat16> hx(M * K);
    std::vector<__half> hw_f16(N * K);
    for (auto& v : hx) v = __float2bfloat16_rn(nd(rng));
    for (auto& v : hw_f16) v = __float2half(nd(rng));
    Dev<__nv_bfloat16> dx(M * K), dw_bf(N * K), dyb(M * N);
    Dev<__half> dw_f16(N * K);
    Dev<uint8_t> dw_l2((size_t)N * K * 2);
    Dev<float> dyf(M * N);
    dx.h2d(hx); dw_f16.h2d(hw_f16);
    dsk::f16_to_bf16(dw_f16.p, dw_bf.p, (size_t)N * K, 0);
    dsk::tile_fp8(reinterpret_cast<const uint8_t*>(dw_bf.p), dw_l2.p, N, K * 2, 0);
    dsk::gemm_bf16_p(dx.p, M, dw_l2.p, N, K, dyf.p, 0);
    dsk::gemm_bf16_p(dx.p, M, dw_l2.p, N, K, nullptr, 0, dyb.p);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> hf; dyf.d2h(hf);
    std::vector<__nv_bfloat16> hb; dyb.d2h(hb);
    double max_diff = 0.0;
    for (size_t i = 0; i < hf.size(); ++i) {
      float ref_bf = __bfloat162float(__float2bfloat16_rn(hf[i]));
      max_diff = std::max(max_diff, (double)std::fabs(__bfloat162float(hb[i]) - ref_bf));
    }
    bool ok = (max_diff == 0.0);
    if (!ok) ++g_fails;
    std::printf("[%-26s] max_diff=%.3e  %s\n", "gemm_bf16_p_yb (f16->l2)", max_diff, ok ? "PASS" : "FAIL");
  }

  // 7. f16_to_fp8_block32: exact round-trip for E4M3*2^e values + gemv_fp8 parity vs gemv_bf16
  {
    const int N = 256, K = 512;
    std::vector<uint8_t> hq_ref(N * K), hs_ref((N / 32) * (K / 32));
    std::vector<__half> hf16(N * K);
    std::uniform_int_distribution<int> edist(122, 130);
    for (int bn = 0; bn < N / 32; ++bn) {
      for (int bk = 0; bk < K / 32; ++bk) {
        uint8_t e = (uint8_t)edist(rng);
        hs_ref[bn * (K / 32) + bk] = e;
        float sc = std::ldexp(1.0f, (int)e - 127);
        for (int r = 0; r < 32; ++r) {
          for (int c = 0; c < 32; ++c) {
            float v = nd(rng) * 100.f;
            uint8_t q = (uint8_t)__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
            if (r == 0 && c == 0) q = (uint8_t)__nv_cvt_float_to_fp8(448.f, __NV_SATFINITE, __NV_E4M3);
            hq_ref[(bn * 32 + r) * K + bk * 32 + c] = q;
            __nv_fp8_e4m3 fp8; fp8.__x = q;
            hf16[(bn * 32 + r) * K + bk * 32 + c] = __float2half((float)fp8 * sc);
          }
        }
      }
    }
    Dev<__half> df16(N * K);
    Dev<uint8_t> dq(N * K), ds((N / 32) * (K / 32));
    df16.h2d(hf16);
    dsk::f16_to_fp8_block32(df16.p, dq.p, ds.p, N, K, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<uint8_t> hq_out, hs_out;
    dq.d2h(hq_out); ds.d2h(hs_out);
    double max_err = 0.0;
    for (int r = 0; r < N; ++r) {
      for (int c = 0; c < K; ++c) {
        uint8_t e = hs_out[(r / 32) * (K / 32) + (c / 32)];
        __nv_fp8_e4m3 fp8; fp8.__x = hq_out[r * K + c];
        float rec = (float)fp8 * std::ldexp(1.0f, (int)e - 127);
        max_err = std::max(max_err, (double)std::fabs(rec - __half2float(hf16[r * K + c])));
      }
    }
    bool ok = (max_err == 0.0);
    if (!ok) ++g_fails;
    std::printf("[%-26s] max_err=%.3e  %s\n", "f16_to_fp8_block32", max_err, ok ? "PASS" : "FAIL");
  }

  // 8. gemv_exl3_pair bit-exact parity vs two separate gemv_exl3 calls (M=1, 6, 12; 5 bpw)
  {
    const int K = 5120, N0 = 640, N1 = 256, bpw = 5;
    const size_t pu16 = dsk::exl3_packed_u16(bpw);
    std::vector<uint16_t> t0((size_t)(K / 16) * (N0 / 16) * pu16), t1((size_t)(K / 16) * (N1 / 16) * pu16);
    for (auto& v : t0) v = (uint16_t)rng();
    for (auto& v : t1) v = (uint16_t)rng();
    std::vector<__half> su0(K), su1(K), sv0(N0), sv1(N1);
    for (int i = 0; i < K; ++i) su0[i] = __float2half((rng() & 1) ? 1.f : -1.f), su1[i] = __float2half((rng() & 1) ? 1.f : -1.f);
    for (int i = 0; i < N0; ++i) sv0[i] = __float2half(0.05f * nd(rng));
    for (int i = 0; i < N1; ++i) sv1[i] = __float2half(0.05f * nd(rng));
    Dev<uint16_t> dt0(t0.size()), dt1(t1.size()); dt0.h2d(t0); dt1.h2d(t1);
    Dev<__half> dsu0(K), dsu1(K), dsv0(N0), dsv1(N1), dxh(2 * 16 * K);
    dsu0.h2d(su0); dsu1.h2d(su1); dsv0.h2d(sv0); dsv1.h2d(sv1);
    double max_diff = 0.0;
    for (int M : {1, 6, 12}) {
      std::vector<__nv_bfloat16> hx(M * K);
      for (auto& v : hx) v = __float2bfloat16_rn(nd(rng));
      Dev<__nv_bfloat16> dx(M * K), r0(M * N0), r1(M * N1), p0(M * N0), p1(M * N1);
      dx.h2d(hx);
      dsk::gemv_exl3(dx.p, M, dt0.p, dsu0.p, dsv0.p, N0, K, bpw, nullptr, r0.p, dxh.p, 0);
      dsk::gemv_exl3(dx.p, M, dt1.p, dsu1.p, dsv1.p, N1, K, bpw, nullptr, r1.p, dxh.p, 0);
      dsk::gemv_exl3_pair(dx.p, M, dt0.p, dsu0.p, dsv0.p, N0, p0.p, dt1.p, dsu1.p, dsv1.p, N1, p1.p, K, bpw, dxh.p, 0);
      CUDA_CHECK(cudaDeviceSynchronize());
      std::vector<__nv_bfloat16> hr0, hr1, hp0, hp1;
      r0.d2h(hr0); r1.d2h(hr1); p0.d2h(hp0); p1.d2h(hp1);
      for (size_t i = 0; i < hr0.size(); ++i)
        max_diff = std::max(max_diff, (double)std::fabs(__bfloat162float(hr0[i]) - __bfloat162float(hp0[i])));
      for (size_t i = 0; i < hr1.size(); ++i)
        max_diff = std::max(max_diff, (double)std::fabs(__bfloat162float(hr1[i]) - __bfloat162float(hp1[i])));
    }
    bool ok = (max_diff == 0.0);
    if (!ok) ++g_fails;
    std::printf("[%-26s] max_diff=%.3e  %s\n", "gemv_exl3_pair (M=1,6,12)", max_diff, ok ? "PASS" : "FAIL");
  }
}

}  // namespace

int main(int argc, char** argv) {
  std::string ckpt;
  bool do_bench = false;
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--ckpt" && i + 1 < argc) ckpt = argv[++i];
    else if (std::string(argv[i]) == "--bench") do_bench = true;
  }

  std::mt19937 rng(12345);
  test_exl3_helpers(rng);

  if (!ckpt.empty()) {
    std::printf("Opening EXL3 checkpoint: %s\n", ckpt.c_str());
    dsw::Checkpoint ck = dsw::Checkpoint::open(ckpt);
    // Test real checkpoint tensors covering ALL bitrates: 2, 3, 4, 5, 6, 8 bpw!
    const char* mods[] = {
        "layers.18.ffn.experts.0.w1",      // 2 bpw
        "layers.0.ffn.experts.0.w1",       // 3 bpw
        "layers.2.engram.wkv",             // 4 or 5 bpw (slice to first 512 cols)
        "layers.0.attn.wkv",               // 6 bpw (5120 -> 512)
        "layers.1.attn.wkv",               // 5 bpw (5120 -> 512)
        "layers.2.attn.indexer.wk",        // 8 bpw (512 -> 128)
    };
    for (const char* m : mods) {
      if (ck.tensors.find(std::string(m) + ".trellis") == ck.tensors.end()) continue;
      auto r = load_real_exl3(ck, m);
      // Cap N to <= 512 for fast CPU FP64 verification (still tests full K and multiple 128-pt Hadamard blocks!)
      int N_test = std::min(r.N, 512);
      if (N_test < r.N) {
        const size_t pu16 = dsk::exl3_packed_u16(r.bpw);
        std::vector<uint16_t> tr_sub((size_t)(r.K / 16) * (N_test / 16) * pu16);
        for (int kb = 0; kb < r.K / 16; ++kb)
          std::memcpy(&tr_sub[(size_t)kb * (N_test / 16) * pu16],
                      &r.trellis[(size_t)kb * (r.N / 16) * pu16],
                      (size_t)(N_test / 16) * pu16 * 2);
        r.trellis = std::move(tr_sub);
        r.svh.resize(N_test);
        r.N = N_test;
      }
      test_one_linear(m, r.trellis, r.suh, r.svh, r.K, r.N, r.bpw, rng, true);
    }
    // Find a real 4-bpw shared_experts tensor and test it too!
    for (int L = 0; L < 40; ++L) {
      std::string nm = "layers." + std::to_string(L) + ".ffn.shared_experts.w1";
      const auto& tt = ck.at(nm + ".trellis");
      if (tt.shape[2] / 16 == 4) {
        auto r = load_real_exl3(ck, nm);
        int N_test = 512;
        const size_t pu16 = dsk::exl3_packed_u16(r.bpw);
        std::vector<uint16_t> tr_sub((size_t)(r.K / 16) * (N_test / 16) * pu16);
        for (int kb = 0; kb < r.K / 16; ++kb)
          std::memcpy(&tr_sub[(size_t)kb * (N_test / 16) * pu16],
                      &r.trellis[(size_t)kb * (r.N / 16) * pu16],
                      (size_t)(N_test / 16) * pu16 * 2);
        r.svh.resize(N_test);
        test_one_linear(nm.c_str(), tr_sub, r.suh, r.svh, r.K, N_test, 4, rng, true);
        break;
      }
    }
    // Test real MoE on layers.0 (3 bpw) and layers.18 (2 or 2.5 bpw)!
    const int l0_bpw = dsk::exl3_bpw_from_dim(ck.at("layers.0.ffn.experts.0.w1.trellis").shape[2]);
    const int l18_bpw = dsk::exl3_bpw_from_dim(ck.at("layers.18.ffn.experts.0.w1.trellis").shape[2]);
    test_real_moe(ck, 0, l0_bpw, rng);
    test_real_moe(ck, 18, l18_bpw, rng);
  } else {
    // Synthetic self-contained test across all bitrates bpw = 2, 2.5 (25), 3..8
    std::uniform_int_distribution<int> u16d(0, 65535);
    std::uniform_real_distribution<float> sd(-1.0f, 1.0f);
    for (int bpw : {2, 25, 3, 4, 5, 6, 7, 8}) {
      const int K = 512, N = 256;
      const size_t pu16 = dsk::exl3_packed_u16(bpw);
      std::vector<uint16_t> tr((size_t)(K / 16) * (N / 16) * pu16);
      for (auto& v : tr) v = uint16_t(u16d(rng));
      std::vector<__half> suh(K), svh(N);
      for (auto& v : suh) v = __float2half(sd(rng) < 0 ? -0.1f : 0.1f);
      for (auto& v : svh) v = __float2half(sd(rng) < 0 ? -0.5f : 0.5f);
      char tag[32];
      std::snprintf(tag, sizeof tag, "synth_%dbpw", bpw);
      test_one_linear(tag, tr, suh, svh, K, N, bpw, rng, true);
    }
  }

  if (do_bench) bench_exl3();

  std::printf("\nTotal EXL3 failures: %d\n", g_fails);
  return g_fails ? 1 : 0;
}
