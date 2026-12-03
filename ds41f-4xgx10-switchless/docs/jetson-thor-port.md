# Porting `ds41f-4xgx10-switchless` to 2× NVIDIA Jetson AGX Thor (TP=2, EXL3, `/dev/mgbe_zc`, DSpark Speculative Decoding)

This document details how the `ds41f-4xgx10-switchless` DeepSeek-V4.1-Flash inference engine—originally engineered for **4× NVIDIA DGX Spark (GB10, `sm_121a`)** using **FP8/MXFP4 weights** over **ConnectX-7 200GbE RoCEv2**—was ported to **2× NVIDIA Jetson AGX Thor (`sm_110a`)** using **EXL3 2.9-bpw quantization** over **4×25GbE direct-attached zero-copy MGBE (`/dev/mgbe_zc`)**, together with every optimization performed and the measured performance improvements at each stage.

---

## 1. Executive Summary & Headline Results

Running a 256B-class sparse MoE + Engram model (DeepSeek-V4.1-Flash-1017) with a **1M-token context window**, **lossless MTP speculative decoding**, and **multi-session batching** on two 128 GiB Jetson AGX Thor modules required five major engineering pillars:

1. **Architecture & TP=2 Port**: Adapting `sm_121a` kernels to Jetson Thor's `sm_110a` (Blackwell 5th-gen `tcgen05.mma` + TMEM) and parameterizing the entire engine (`comm`, `model`, `attn`, `dspark`, `weights`, `engram`) from hardcoded `TP=4` to compile-time `DSGB10_TP=2` while keeping `TP=4` / FP8 intact.
2. **4×25GbE Zero-Copy Direct Interconnect (`/dev/mgbe_zc`)**: Replacing ConnectX-7 RDMA with a custom user-space split-header DDP L2 transport over 4 direct-cabled 25GbE Tegra MGBE ports, achieving **18.83 GB/s** reduce-scatter bandwidth and surviving **5% synthetic bidirectional packet loss** with zero errors.
3. **EXL3 (`mul1` Trellis) Quantization Pipeline**: Packing all 40 transformer layers + 149 `mtp.0..2` draft tensors into **98.50 GiB per node** (leaving headroom for a 4.51 GiB RAM + 32 GiB disk session store and 2 GiB Engram cache), backed by custom fused EXL3 decode and prefill CUDA kernels.
4. **Thor Kernel & Pipeline Optimizations**: Pushing EXL3 prefill from **~651 tok/s** (naive kernel baseline) / **1,844–2,130 tok/s** (initial `M=2048` live service) to **2,472–2,592 tok/s** (`2,223 tok/s` at 248K context), and doubling steady-state decode from **14.2 tok/s** to **27.3–28.1 tok/s** (`~80%` of Thor's 273 GB/s LPDDR5X memory bandwidth ceiling).
5. **Lossless EXL3 DSpark Speculative Decoding + Determinism Fixes**: Porting the 3-block MTP drafter + Markov/confidence heads to EXL3 + TP=2 and fixing two subtle GPU memory-safety bugs (a multi-wave `xh1` aliasing race in `gemv_exl3_shared_ffn` and L1 cache coherence in Split-K reductions), delivering **100% bit-exact greedy parity** with `--no-spec` at **45.2–61.2 tok/s** single-stream decode (**1.59×–2.10×** speedup) and **71.0 tok/s** decode aggregate across 4 concurrent sessions.

### End-to-End Progression on 2× Jetson AGX Thor (`thor` ↔ `thor2`)

| Stage | Prefill (12K–40K ctx) | Single-Stream Decode | Batch-4 Decode (agg) | Greedy Exact vs `--no-spec` |
|---|---:|---:|---:|:---:|
| Initial EXL3 TP=2 port (`M=2048`, `--no-spec`) | 1,844–2,130 tok/s | 14.1–14.2 tok/s (`70.4 ms/tok`) | — | baseline |
| + Prefill optimizations (`M=4096`, `tcgen05`, fused MoE, FFN/RS overlap) | **2,472–2,592 tok/s** (`2,223 tok/s` @ 248K) | 14.1 tok/s | — | exact |
| + Decode optimizations (Split-K, grouped `wo_a`, fused `sh_ffn`, peeled `cp.async`, `l2pf`) | **2,484–2,592 tok/s** | **27.3–28.1 tok/s** (`35.6 ms/tok`, **2.0×**) | — | exact |
| + Lossless DSpark Speculative Decoding (`--draft-markov8`, `--spec-gate ratio`) | **2,484–2,592 tok/s** | **45.2–61.2 tok/s** (**3.2×–4.3×** vs initial; **1.59×–2.10×** vs `--no-spec`) | **71.0 tok/s** (`63.2 tok/s` end-to-end) | **100% BIT-EXACT** |

---

## 2. Platform Comparison: 4× DGX Spark (GB10) vs. 2× Jetson AGX Thor

| Subsystem | Original Target: 4× DGX Spark (GB10) | New Target: 2× Jetson AGX Thor | Key Porting Implication |
|---|---|---|---|
| **GPU Architecture** | Blackwell `sm_121a` (48 SMs/node, 192 SMs total) | Blackwell `sm_110a` (20 SMs/node, 40 SMs total) | `sm_110a` uses 5th-gen `tcgen05.mma` + TMEM (`cta_group::1`) rather than `sm_121a` `mma.sync` FP8/FP4 block-scaled tensor cores; narrow matrices under-fill 20 SMs without Split-K |
| **Memory Capacity** | 4 × 128 GiB = **512 GiB** unified LPDDR5X | 2 × 128 GiB = **256 GiB** unified LPDDR5X | FP8/MXFP4 checkpoint does not fit in 256 GiB → requires **EXL3 2.9-bpw** (`98.50 GiB/node` incl. MTP drafter) |
| **Memory Bandwidth** | ~273 GB/s per node (1,092 GB/s aggregate) | ~273 GB/s per node (546 GB/s aggregate) | Decode is strictly memory-bandwidth bound; every byte saved and every SM wave kept busy directly yields tok/s |
| **Interconnect** | 2× ConnectX-7 200GbE RoCEv2 RDMA ring | 4× 25GbE Tegra MGBE direct copper cables (100 Gbps/dir) | No InfiniBand/RoCE verbs → custom `/dev/mgbe_zc` user-space zero-copy L2 DDP transport with packet-loss recovery |
| **Tensor Parallelism** | `TP=4` (hardcoded in `config.h`, `dspark.h`, `ring.cpp`, `plan.cpp`) | `TP=2` (`-DDSGB10_TP=2`) | Every sharded dimension (`kHeads`, `kQ`, `kOPart`, `kInterPart`, `kVocabPart`, `kHcPart`, `kGatePart`) doubles per rank |
| **Host CPU & Coherency** | ARM64 Grace, PCIe snooping RDMA | ARM64 Neoverse-V3AE, non-snooping MGBE DMA | Explicit ARM64 cache maintenance (`dc cvac` / `dc civac` + `dsb sy`) required between CPU, GPU (`__ldcv`), and MGBE DMA |

---

## 3. Porting Architecture

### 3.1 Build System & `sm_110a` Architecture Support
- **[engine/CMakeLists.txt](file:///home/test/work/pico-dgx-ds4/ds41f-4xgx10-switchless/engine/CMakeLists.txt)**: Added `-DDSGB10_ARCH=110a` (defining `DSGB10_SM110` for CUDA/C++) and `-DDSGB10_TP=2|4` (defining `DSGB10_TP`), allowing side-by-side builds (`engine/build-tp2` for Thor TP=2 and `engine/build` for GB10 TP=4) from the same source tree.
- **[engine/kernels/common.cuh](file:///home/test/work/pico-dgx-ds4/ds41f-4xgx10-switchless/engine/kernels/common.cuh)** & **[engine/kernels/prefill_tcgen05.cuh](file:///home/test/work/pico-dgx-ds4/ds41f-4xgx10-switchless/engine/kernels/prefill_tcgen05.cuh)**: Abstracted Blackwell PTX differences between `sm_121a` (`mma.sync.aligned.m16n8k32` FP8/FP4) and `sm_110a` (`tcgen05.mma.cta_group::1.kind::f16`, TMEM `tcgen05.alloc`/`ld`/`dealloc`, `SWIZZLE_128B` / `SWIZZLE_64B` descriptors, and `mma.sync.aligned.m16n8k16` FP16).
- **[engine/attn/sparse_attn.cu](file:///home/test/work/pico-dgx-ds4/ds41f-4xgx10-switchless/engine/attn/sparse_attn.cu)**, **[engine/attn/indexer.cu](file:///home/test/work/pico-dgx-ds4/ds41f-4xgx10-switchless/engine/attn/indexer.cu)**, **[engine/kernels/prefill_attn.cu](file:///home/test/work/pico-dgx-ds4/ds41f-4xgx10-switchless/engine/kernels/prefill_attn.cu)**: Adapted attention and indexer kernels for `sm_110a` and TP=2 head counts (`kHeads = 32` per rank vs 16 at TP=4).

### 3.2 Parameterizing Tensor Parallelism (`TP=4` → `TP=2`)
Every per-rank sharded constant was derived from `kRanks = DSGB10_TP` so TP=4 remains bit-for-bit identical while TP=2 cleanly doubles per-rank slices:
- **[engine/model/config.h](file:///home/test/work/pico-dgx-ds4/ds41f-4xgx10-switchless/engine/model/config.h)**: `kVocabPart = 129280 / kRanks` (`64640`), `kQaPart = 1280 / kRanks` (`640`), `kKvPart = 512 / kRanks` (`256`), `kHeads = 64 / kRanks` (`32`), `kQ = kHeads * 512` (`16384`), `kOGroups = 8 / kRanks` (`4`), `kOPart = 8192 / kRanks` (`4096`), `kInterPart = 2304 / kRanks` (`1152`), `kGatePart = 384 / kRanks` (`192`), `kHcDim / kRanks` (`10240`).
- **[engine/dspark/dspark.h](file:///home/test/work/pico-dgx-ds4/ds41f-4xgx10-switchless/engine/dspark/dspark.h)** & **[engine/dspark/dspark.cu](file:///home/test/work/pico-dgx-ds4/ds41f-4xgx10-switchless/engine/dspark/dspark.cu)**: Replaced all 10 hardcoded TP=4 constants (`320, 128, 16, 8192, 2048, 32, 576, 1280, 10, 5120`) with TP-scaled equivalents (`kQaPart`, `kKvPart`, `kHeads`, `kQ`, `kOGroups`, `kOPart`, `kGatePart`, `kInterPart`, `kMainOutPart`, `kHcChunksRank`, `kHcPart`, `kVocabRank`). All EXL3 TP=2 matrix dimensions are exact multiples of 128.
- **[engine/comm/collectives.cu](file:///home/test/work/pico-dgx-ds4/ds41f-4xgx10-switchless/engine/comm/collectives.cu)** & **[engine/comm/ring.cpp](file:///home/test/work/pico-dgx-ds4/ds41f-4xgx10-switchless/engine/comm/ring.cpp)**: Added 2-rank direct-exchange collective paths (`allreduce_f32`, `allreduce_bf16`, `reduce_scatter`, `allgather`, `argmax_rows`) eliminating unnecessary multi-hop ring stages when `kRanks == 2`.
- **[engine/weights/plan.cpp](file:///home/test/work/pico-dgx-ds4/ds41f-4xgx10-switchless/engine/weights/plan.cpp)** & **[engine/engram/engram.h](file:///home/test/work/pico-dgx-ds4/ds41f-4xgx10-switchless/engine/engram/engram.h)**: Updated sharding plans for both 2-rank `.dsw` packing and 2-way Engram NVMe table splitting.

### 3.3 4×25GbE Zero-Copy Direct Interconnect (`/dev/mgbe_zc`)
Because Jetson AGX Thor lacks RoCE/IB HCAs and connects directly over 4×25GbE MGBE copper cables (`mgbe0_0`..`mgbe3_0`), we built a dedicated user-space zero-copy backend:
- **[engine/comm/ring_mgbe.cpp](file:///home/test/work/pico-dgx-ds4/ds41f-4xgx10-switchless/engine/comm/ring_mgbe.cpp)** & **[engine/comm/mgbe_zc_uapi.h](file:///home/test/work/pico-dgx-ds4/ds41f-4xgx10-switchless/engine/comm/mgbe_zc_uapi.h)**:
  - **Dual-Queue Architecture per Rail**: Each of the 4 MGBE ports runs a dedicated worker thread with two hardware VDMA queues—`ctrl_q` (control frames + 0.5-RTT eager transfers for small payloads `<= kEagerMaxPerRail`) and `data_q` (Header-Data Split / SPH Direct Data Placement zero-copy bulk transfers directly into CUDA-mapped `CU_MEM_ALLOCATION_TYPE_PINNED` `HostRegion` buffers).
  - **4-Rail Striping**: Payloads larger than `kStripeMinBytes` are striped 4 ways across `mgbe0_0..mgbe3_0` in parallel, with per-rail completion flags (`flag_mask`) releasing the GPU collective kernel without CPU involvement on the GPU fast path.
  - **ARM64 Non-Snooping Coherency**: Explicit `dc cvac` / `dc civac` + `dsb sy` maintenance ensures zero stale cache-line collisions between MGBE DMA, CPU eager copies, and GPU `__ldcv` loads.
  - **Synchronized 3-Step DDP Packet-Loss Recovery** (resolved a livelock encountered during long-context stress testing):
    1. On a bulk gap or timeout, RX transitions to `kRxWaitQuiesce`, sends `kWireNack`, and drains in-flight packets until TX empties `data_q` and replies `kWireFlushAck`.
    2. RX transitions to `kRxDrainFifo`, posting scratch descriptors into a bounce buffer to drain Tegra MGBE's hardware MTL RX FIFO until quiet so stray packets never leak into the next DDP window.
    3. RX transitions to `kRxPadFlush`, sending `kWireFlushPadReq` for exact `hw_rx_posted() = rx_prod - rx_cons` remaining descriptors; TX replies with 64-byte `kWireFlushPad` frames, cleanly re-aligning RX descriptors before resuming from `rx_base_pkt` with a fresh `cts_gen`.
- **[fleet/thor_tp2.conf](file:///home/test/work/pico-dgx-ds4/ds41f-4xgx10-switchless/fleet/thor_tp2.conf)**: 2-node fleet descriptor mapping `thor` (`192.168.100..103.38`) ↔ `thor2` (`192.168.100..103.39`) with `TRANSPORT=mgbe_zc` and `MGBE_PORTS=0,1,2,3`.

### 3.4 EXL3 (`mul1` Trellis) Weight Format & Kernel Suite
To fit DeepSeek-V4.1-Flash-1017 into 2×128 GiB while maintaining high accuracy (Mia-AiLab `DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw`, with Engram tables on NVMe):
- **[engine/weights/dsw.h](file:///home/test/work/pico-dgx-ds4/ds41f-4xgx10-switchless/engine/weights/dsw.h)**, **[plan.cpp](file:///home/test/work/pico-dgx-ds4/ds41f-4xgx10-switchless/engine/weights/plan.cpp)**, **[safetensors.cpp](file:///home/test/work/pico-dgx-ds4/ds41f-4xgx10-switchless/engine/weights/safetensors.cpp)**: Added `DType::EXL3` (`trellis` + `suh`/`svh` FP16 Hadamard scales), packing all 40 main layers (2–3 bpw routed experts, 5 bpw attention/shared FFN, 6 bpw LM head) plus all 149 `mtp.0..2` drafter tensors (4 bpw EXL3) into **98.50 GiB** per rank (`rank0.dsw`, `rank1.dsw`).
- **[engine/kernels/exl3.cuh](file:///home/test/work/pico-dgx-ds4/ds41f-4xgx10-switchless/engine/kernels/exl3.cuh)** & **[engine/kernels/exl3.cu](file:///home/test/work/pico-dgx-ds4/ds41f-4xgx10-switchless/engine/kernels/exl3.cu)**: Built a complete from-scratch CUDA kernel suite covering 128-point warp Walsh-Hadamard transforms (`had128_warp`), on-the-fly `mul1` trellis dequantization (`dq8_mul1<BPW>` for 2–8 bpw), Split-K decode GEMVs, grouped `wo_a` GEMV, fused shared-expert SwiGLU FFN, deduplicated routed decode MoE, fused register-direct prefill MoE, and `sm_110a` `tcgen05` prefill GEMMs.
- **[engine/kernels/tests/test_exl3.cu](file:///home/test/work/pico-dgx-ds4/ds41f-4xgx10-switchless/engine/kernels/tests/test_exl3.cu)**: Full synthetic (2–8 bpw) + real checkpoint verification and microbenchmark harness (`44/44` tests passing, `0` failures).

### 3.5 Lossless DSpark MTP Speculative Decoding for EXL3 + TP=2
- **[engine/dspark/dspark.h](file:///home/test/work/pico-dgx-ds4/ds41f-4xgx10-switchless/engine/dspark/dspark.h)** & **[engine/dspark/dspark.cu](file:///home/test/work/pico-dgx-ds4/ds41f-4xgx10-switchless/engine/dspark/dspark.cu)**:
  - Loaded `mtp.0.main_proj`, `mtp.0..2` EXL3 attention/MoE/shared-expert tensors, 6-bpw `head`, and raw F16 metadata tensors (`gate.weight`, `gate.bias`, `confidence_head.proj.weight`, `markov_head.head.weight`).
  - Implemented full EXL3 paths for `Draft::accept()`, `Draft::draft()`, `Draft::enable_batch()`, `Draft::draft_batch()`, `Draft::draft_batch_head()`, and `Draft::draft_batch_wide()`.
  - Updated `k_moe_exl3_plan` and `k_moe_exl3_combine` to skip zero-weight slots (`rw[k] == 0.f`), allowing DSpark's top-3 router (`zdup = true`) to run at 2× speed with zero double-counting.
- **[engine/model/spec.cu](file:///home/test/work/pico-dgx-ds4/ds41f-4xgx10-switchless/engine/model/spec.cu)** & **[engine/model/model.cu](file:///home/test/work/pico-dgx-ds4/ds41f-4xgx10-switchless/engine/model/model.cu)**:
  - Bumped `RingComm::kBlock` from 128 KiB → **256 KiB** for TP=2 wide gathers (`80 × (640 + 256) × 2 = 143 KiB`).
  - Parameterized `bind_spec()` mHC `hc_fn` allgather by `hc_part = kHcDim / kRanks` (`10240` at TP=2).
  - Converted EXL3 F16 `gate` → BF16 L2 allgather, `gate_bias` → F32 (`dsk::f16_to_f32`), `conf` → BF16, and `markov_head` → BF16 L2 (which seamlessly feeds `--draft-markov8` FP8 quantization).
  - Guarded FP8/MXFP4 draft head creation behind `!is_exl3` (EXL3 uses its native 6-bpw `ex_head`) and called `dsk::exl3_init()` prior to CUDA Graph capture so Split-K scratch buffers are never lazily `cudaMalloc`'d inside `spec_graphs()`.

---

## 4. Performance Optimizations & Measured Improvements

### 4.1 Prefill Optimizations (`~651 tok/s` naive → `1,844–2,130 tok/s` → `2,472–2,592 tok/s`)

| Optimization | Mechanism | Measured Kernel / End-to-End Gain |
|---|---|---|
| **1. `k_gemm_f16_tc5` `sm_110a` Tuning** ([exl3.cu](file:///home/test/work/pico-dgx-ds4/ds41f-4xgx10-switchless/engine/kernels/exl3.cu)) | Serpentine 2D L2-swizzled CTA scheduling (`GROUP_N=4` for `BN=256`, `GROUP_N=8` for `BN=128`), 4-stage `cp.async` buffering (`192 KiB` SMEM), XOR-swizzled `float4` TMEM epilogue removing 32-way SMEM bank conflicts, 8-warp `k_had128`, adaptive 40 MiB single-slab reconstruction | Standalone `tcgen05` FP16 GEMM: **30.5 → 100.7 TFLOPS** (saturating Thor's 1,150 GB/s L2 read ceiling). Dense 1-layer EXL3 (`M=4096`): `22.90 ms → 13.90 ms` (**1.65×**; `wo_b` **68.6 TFLOPS**, `wq_b` **55.0 TFLOPS**). |
| **2. Hybrid `M`-Threshold Dispatch** | `M <= 128` (CED replay) runs fused in-SMEM `k_gemm_exl3_tc5` (zero weight slab DRAM traffic → 20-layer 128-tok replay in `~120 ms`); `M > 128` (encoder prefill) reconstructs slab once + pure `k_gemm_f16_tc5` | Beats fused-only (`46.9 TFLOPS`) by **+46%** on large encoder matrices while eliminating slab overhead on short replays. |
| **3. Fused Register-Direct `moe_exl3_prefill`** ([exl3.cu](file:///home/test/work/pico-dgx-ds4/ds41f-4xgx10-switchless/engine/kernels/exl3.cu)) | Single-pass $O(E)$ bucketing (`2.4 ms → 0.1 ms/layer`), coalesced `k_moe_exl3_pf_pre_had`, 3-tier register-direct `mma.sync.m16n8k16` + `ldmatrix.x4` (`MR={4,2,1}`) feeding `dq8_mul1` directly into MMA registers (`REG=64, STACK=0`, 4 CTAs/SM), fused SwiGLU + `had128` + `uint4` combine. Empirically outperformed in-SMEM `tcgen05` MoE (`62.2 ms` vs `42.1 ms` at `M=4096`) due to proxy-fence and occupancy overhead. | `M=2048` 3bpw MoE: `146.7 ms → 23.29 ms` (**6.30×**). `M=4096` 3bpw MoE: `155.1 ms → 35.22–42.1 ms` (**3.7×–4.4×**). |
| **4. `--prefill-rows 4096` + FFN / Reduce-Scatter Overlap** ([model/prefill.cu](file:///home/test/work/pico-dgx-ds4/ds41f-4xgx10-switchless/engine/model/prefill.cu)) | Skipped unused FP8 prefill buffers in EXL3 mode (fitting `M=4096` in `3.28–3.63 GiB`); ran shared FFN on side stream `sb` concurrently with routed `W1/W3`, and streamed routed `DOWN` in 4 column groups (`1280` cols each) overlapped with fused `moe_exl3_combine_rs` on high-priority comm stream `p.cs`. | Live 2-node prefill: `1,844–2,130 tok/s` (`M=2048`) → **`2,472–2,592 tok/s`** (`M=4096`, **+21% to +40%**), holding **`2,429 tok/s`** at 161K ctx and **`2,223 tok/s`** at **248K ctx**. |

### 4.2 Decode Optimizations (`14.2 tok/s` → `27.3–28.1 tok/s`, **2.0× speedup**)

At `M=1` on Jetson Thor's 20 SMs, standard N-tiled GEMVs left most SMs idle on narrow matrices (`wkv` had only 2 N-blocks = 10% SM utilization; `wq_a` had 5 N-blocks = 25% utilization). Four targeted optimizations doubled live decode speed:

| Kernel (`M=1`, TP=2) | Before | After | Speedup | Key Technique |
|---|---:|---:|---:|---|
| `wkv` (`0.8 MB`, 5bpw) | ~125 µs | **21.0 µs** | **~6.0×** | Deterministic single-launch Split-K (`k_gemv_exl3_sk`, `SK=32`, L2-resident 2 MiB partial buffer) |
| `wq_a` (`2.0 MB`, 5bpw) | ~125 µs | **36.7 µs** | **~3.4×** | Single-launch Split-K (`SK=16`) + `RB=1` specialization + peeled 4-stage `cp.async` K-loop |
| `wo_a` 4× grouped (`10.5 MB`, 5bpw) | ~400 µs | **118.9 µs** | **~3.4×** | `gemv_exl3_grouped`: fused all 4 `wo_a` slices into 1 Split-K launch (vs 8 serial launches) |
| `sh_ffn` fused (`11.1 MB`, 5bpw) | ~320 µs | **99.2 µs** (`111.5 GB/s`) | **~3.2×** | `gemv_exl3_shared_ffn`: fused `w1+w3+SwiGLU+suh2+had128` + Split-K `w2`, overlapped on side stream `sb` with router + routed MoE |
| `head` (`248 MB`, 6bpw) | 1,283 µs (`193.5 GB/s`) | **1,155 µs (`215.0 GB/s`)** | **1.11×** | `RB=1` peeled 4-stage `cp.async` (`SK=1`), hitting ~79% of Thor's theoretical LPDDR5X peak |
| `moe` 3bpw / 2bpw (6 experts) | 397 µs / 404 µs | **368.5 µs / 357.3 µs** | **1.08–1.13×** | 8-warp `k_moe_exl3_pre` (`30` vs `240` CTAs), peeled `cp.async` + `RB=1`, 20-CTA `combine`, EXL3 `l2pf` |
| **Live 2-Node TP=2 Decode** | **14.1–14.2 tok/s (`70.4 ms/tok`)** | **27.3–28.1 tok/s (`35.6 ms/tok`)** | **2.0×** | All above combined inside CUDA Graphs |

### 4.3 Speculative Decoding Optimizations (`27.3 tok/s` → `45.2–61.2 tok/s`, **1.59×–2.10×** further speedup)

With EXL3 DSpark enabled on TP=2, measured per-step GPU latencies on Thor are:
- **Draft + accept overhead**: Only **~4.4 ms** (`R=1` spec step `40.7 ms` vs `36.3 ms` `--no-spec`).
- **Incremental verify row cost**: `R=1..6` steps take **`40.7, 49.3, 56.9, 64.1, 70.6, 76.5 ms`** (`~6.5–8.6 ms` per additional verified draft token).
- **Thor-specific tuning**:
  - Enabled `--draft-markov8` (quantizes the `[64640][256]` Markov head from BF16 33 MB → FP8 16.5 MB, halving bandwidth on all 5 autoregressive Markov steps per draft pass).
  - Switched from TP=4 FP8 defaults (`--spec-cost 19.4,3.6,3.3`) to exact Thor-measured cost curves (`--spec-gate ratio --spec-row-ms 40.7,49.3,56.9,64.1,70.6,76.5 --spec-cost 36.3,7.1,4.4`), dynamically maximizing expected tokens per millisecond at every step.

### 4.4 Critical Bugs Discovered & Resolved During Porting

1. **In-Place Multi-Wave Aliasing Race in `gemv_exl3_shared_ffn` ([exl3.cu](file:///home/test/work/pico-dgx-ds4/ds41f-4xgx10-switchless/engine/kernels/exl3.cu))**:
   - *Symptom*: Non-deterministic token flips between identical greedy runs (`temperature=0.0`) and occasional divergence between `--no-spec` and `--spec`.
   - *Root Cause*: `gemv_exl3_shared_ffn` passed `xh1` as both the input (`[M, 5120]`) and SwiGLU output (`[M, 1152]`) of `k_gemv_exl3_swiglu_sk`. On Thor's 20 SMs (`144` CTAs = 7 waves), wave-0 CTAs (`nb8=0`) finished and overwrote `xh1[0..1151]` while wave-7 CTAs (`nb8=8`) were still reading `xh1`.
   - *Fix*: Allocated a disjoint output slice `xh_out = xh + 2 * M * D` (`M * (2 * D + I)` halves total) across `exl3.cu`, `model.cu`, `dspark.cu`, and `test_exl3.cu`. Immediately restored **100% bit-exact greedy parity** and step-for-step determinism across both the main model and DSpark.
2. **SM L1 Cache Coherence in EXL3 Split-K Reductions ([exl3.cu](file:///home/test/work/pico-dgx-ds4/ds41f-4xgx10-switchless/engine/kernels/exl3.cu))**:
   - *Root Cause*: `k_gemv_exl3_sk`, `k_gemv_exl3_grouped_sk`, and `k_gemv_exl3_swiglu_sk` wrote/read the shared `Exl3SplitKBuf::part[]` across SMs using regular L1-cached loads/stores without an acquire `__threadfence()` after `atomicAdd(&done[nb], 1)`. On Blackwell (`sm_110a`), non-coherent SM L1 caches can serve stale lines from earlier layers' GEMVs.
   - *Fix*: Switched `part[]` and `done[]` writes/reads to L2-coherent `__stcg` / `__ldcg` (`st.global.cg` / `ld.global.cg`) with an explicit acquire `__threadfence()` after the last-CTA check.
3. **`mgbe_zc` DDP Packet-Loss Recovery Livelock ([ring_mgbe.cpp](file:///home/test/work/pico-dgx-ds4/ds41f-4xgx10-switchless/engine/comm/ring_mgbe.cpp))**:
   - *Symptom*: Under high-throughput long-context prefill bursts, a single dropped bulk Ethernet frame caused RX/TX descriptor desynchronization and a 120s watchdog abort.
   - *Fix*: Implemented the synchronized 3-step quiesce-and-drain recovery (`kWireNack → kWireFlushAck → MTL RX FIFO scratch drain → kWireFlushPadReq → kWireFlushPad`), `cts_gen` validation on `kWireBulkData`, exact hardware descriptor accounting (`rx_prod - rx_cons`), and suppressed idle `usleep` while any rail has active TX/RX. Verified under **1% and 5% bidirectional PRNG packet-drop fault injection** (`1,000` bulk all-reduces up to 32 MiB in `0.6 s` / `2.3 s`, `0` errors) and up to **248K live context** with `0` restarts.
4. **CUDA Graph Capture Safety (`dsk::exl3_init()`)**:
   - Pre-initialized `Exl3SplitKBuf` during `Model::Impl::bind()` and `bind_spec()` so `cudaMalloc` is never invoked inside `cudaStreamBeginCaptureToGraph` during `spec_graphs()`.

---

## 5. Comprehensive Benchmark Summary (Live 2× Jetson AGX Thor TP=2)

### 5.1 Interconnect (`ring_test`, 4×25GbE `/dev/mgbe_zc`)
- **Reduce-scatter throughput**: **18.83 GB/s** (`0` errors).
- **Fault-injection resilience**: `1,000` bulk all-reduces (up to 32 MiB) at **1% drop** (`0.6 s`, `0` errors) and **5% drop** (`2.3 s`, `0` errors).

### 5.2 Long-Context Prefill (`--prefill-rows 4096 --max-ctx 1048576`)
- **12K–40K prompt**: **2,472–2,592 tok/s** (marginal chunk rate up to **2,705 tok/s**).
- **161K prompt**: **2,429 tok/s**.
- **248K prompt**: **2,223 tok/s** (`0` restarts).

### 5.3 Speculative Decoding Accuracy & Throughput (`temperature=0.0`, 200 tokens)

| Workload | `--no-spec` (e2e) | Tuned Spec (e2e) | Engine Decode Speed | Speedup vs `--no-spec` | Speedup vs Initial Port (`14.2 tok/s`) | Drafts Accepted / Step | Bit-Exact vs `--no-spec` |
|---|---:|---:|---:|---:|---:|---:|:---:|
| Code (C++20 lock-free ring buffer) | 26.96 tok/s | **56.48 tok/s** | **61.2 tok/s** | **2.10×** | **4.31×** | 3.50 / 4.20 (83%) | **EXACT** |
| Math (induction proof) | 27.31 tok/s | **57.17 tok/s** | **60.5 tok/s** | **2.09×** | **4.26×** | 3.30 / 4.35 (76%) | **EXACT** |
| Prose (speculative decoding explanation) | 27.30 tok/s | **43.35 tok/s** | **45.2 tok/s** | **1.59×** | **3.18×** | 1.79 / 2.55 (70%) | **EXACT** |
| Concurrent 4-session batch (`--slots 4`) | — | **63.2 tok/s agg** | **71.0 tok/s agg** (`12.18 tok/step`) | — | **5.00×** | 416 / 510 (82%) | PASS |
| >2K-token prefix snapshot fork | — | **49.6 tok/s** | **68.0 tok/s** | — | **4.79×** | 4.57 / 4.64 (98%) | PASS |

### 5.4 Memory Footprint per Thor Node (128 GiB Unified LPDDR5X)
- **Weights (`rank0.dsw` / `rank1.dsw`)**: `98.50 GiB` (40 EXL3 layers + 149 `mtp.0..2` EXL3 tensors, loaded in `14.5 s` at `7.28 GB/s`)
- **Prefill buffers (`M=4096`)**: `3.28 GiB`
- **CUDA Graphs (1-session + 4-entry batch spec graphs, up to 1M ctx)**: `0.46 GiB` (`0.20 + 0.26 GiB`)
- **Session KV store**: `4.51 GiB` RAM + `32.0 GiB` NVMe disk spill
- **Engram cache**: `2.0 GiB` RAM + NVMe backing store
- **Headroom**: `3–5 GiB` `MemAvailable` per node

---

## 6. Build & Launch Reference

### Build Both TP=2 (Thor) and TP=4 (GB10)
```bash
# Jetson AGX Thor TP=2 (sm_110a)
cmake -B engine/build-tp2 -S engine -DDSGB10_ARCH=110a -DDSGB10_TP=2
cmake --build engine/build-tp2 --target dsgb10_rank test_exl3 -j$(nproc)
./engine/build-tp2/kernels/test_exl3

# DGX Spark GB10 TP=4 (sm_121a, regression-verified)
cmake -B engine/build -S engine
cmake --build engine/build --target dsgb10_rank -j$(nproc)
```

### Start Live 2-Node Thor TP=2 Service with Tuned Speculative Decoding
```bash
FLEET=fleet/thor_tp2.conf \
DSGB10_ADDR="0.0.0.0" DSGB10_PORT=18893 \
DSGB10_KEY_FILE="/home/test/dsgb10-data/dev-api-key" \
DSGB10_BIN=engine/build-tp2/server/dsgb10_rank \
DSGB10_FRONT_BIN=frontend/target/release/dsfront \
DSGB10_ENGINE_ARGS="--max-ctx 1048576 --prefill-rows 4096 --engram-cache-mib 2048 --slots 4 --draft-markov8 --spec-gate ratio --spec-row-ms 40.7,49.3,56.9,64.1,70.6,76.5 --spec-cost 36.3,7.1,4.4" \
DSGB10_FRONT_ARGS="--tokenizer <path-to-EXL3-checkpoint>/tokenizer.json --encoding 1017 --model-name deepseek-v4.1-flash-1017" \
engine/server/service.sh start
```
