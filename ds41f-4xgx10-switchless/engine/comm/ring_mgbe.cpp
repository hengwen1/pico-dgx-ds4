// Zero-copy 4 x 25GbE inter-Thor TP=2 collectives over /dev/mgbe_zc (Tegra264 MGBE 4.20).
//
// Architecture:
//   - Two Jetson AGX Thor ranks (world == 2) connected directly by 1..4 25GbE MGBE rails
//     (default mgbe0_0..mgbe3_0 = 100 Gbps full-duplex).
//   - HostRegion allocated via cuMemCreate(CU_MEM_LOCATION_TYPE_HOST_NUMA) and registered once
//     via MGBE_ZC_IOC_REG_MR across all MGBE ports (contiguous SMMU IOVAs).
//   - Dedicated CPU-pinned lock-free worker per rail (default cores proxy_cpu..proxy_cpu+3):
//       * Tiny slices (<= 256 B): 0.5-RTT Eager on rail 0 (VDMA ctrl_chan, zero handshake).
//       * Small/decode slices (<= 32 KiB total, <= 8 KiB/rail): 0.5-RTT Eager striped across
//         all active rails in parallel (zero-copy TX gather, 1 jumbo packet/rail).
//       * Bulk/prefill slices (> 32 KiB): True Zero-Copy DDP (SPH=1, 64B header split) on
//         VDMA data_chan striped across all active rails directly into HostRegion SMMU IOVA
//         (RTS -> CTS -> 2-desc gather TX -> DDP RX -> ACK with Go-Back-N loss recovery).
//   - All GPU device structures (DevChannel, Flags, wait_all, CUDA Graphs) remain unchanged.
#include "comm/ring.h"

#include <arpa/inet.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <sched.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "comm/mgbe_zc_uapi.h"
#include "common/check.h"

#define CU_CHECK(x)                                                         \
  do {                                                                      \
    CUresult r_ = (x);                                                      \
    if (r_ != CUDA_SUCCESS) {                                               \
      const char* s_ = "?";                                                 \
      cuGetErrorString(r_, &s_);                                            \
      die("%s:%d: %s: %s", __FILE__, __LINE__, #x, s_);                     \
    }                                                                       \
  } while (0)

namespace comm {
namespace {

enum FlagIdx { kFromPrevA, kFromPrevB, kFromNextA, kFromNextB, kOpp0, kOpp1, kPost, kFlagsPerParity = 8 };

struct Layout2 {
  size_t cap = 0, send[kSlots], peer[kSlots], flags = 0, total = 0;
  size_t flag(int p, int k) const { return flags + (size_t)(p * kFlagsPerParity + k) * sizeof(Flag); }
};

Layout2 make_layout2(size_t cap) {
  Layout2 L;
  L.cap = (cap + 4095) & ~size_t(4095);
  for (int p = 0; p < kSlots; p++) {
    L.send[p] = (0 * kSlots + p) * L.cap;
    L.peer[p] = (1 * kSlots + p) * L.cap;
  }
  L.flags = 2 * kSlots * L.cap;
  L.total = L.flags + kSlots * kFlagsPerParity * sizeof(Flag);
  return L;
}

// ---------------------------------------------------------------- TCP bootstrap helpers

int tcp_listen(const char* ip, int port) {
  int s = socket(AF_INET, SOCK_STREAM, 0);
  if (s < 0) die("comm(mgbe_zc): socket: %s", strerror(errno));
  int one = 1;
  setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons(port);
  if (inet_pton(AF_INET, ip, &a.sin_addr) != 1) die("comm(mgbe_zc): bad address %s", ip);
  if (bind(s, (sockaddr*)&a, sizeof a)) die("comm(mgbe_zc): bind %s:%d: %s", ip, port, strerror(errno));
  if (listen(s, 4)) die("comm(mgbe_zc): listen: %s", strerror(errno));
  return s;
}

int tcp_connect(const char* ip, int port, int timeout_s) {
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons(port);
  if (inet_pton(AF_INET, ip, &a.sin_addr) != 1) die("comm(mgbe_zc): bad address %s", ip);
  auto t0 = std::chrono::steady_clock::now();
  for (;;) {
    int s = socket(AF_INET, SOCK_STREAM, 0);
    if (s < 0) die("comm(mgbe_zc): socket: %s", strerror(errno));
    if (!connect(s, (sockaddr*)&a, sizeof a)) {
      int one = 1;
      setsockopt(s, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
      return s;
    }
    close(s);
    if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(timeout_s))
      die("comm(mgbe_zc): connect %s:%d: %s", ip, port, strerror(errno));
    usleep(100 * 1000);
  }
}

int tcp_accept(int ls, int timeout_s) {
  pollfd pf{ls, POLLIN, 0};
  int r = poll(&pf, 1, timeout_s * 1000);
  if (r == 0) die("comm(mgbe_zc): peer rank did not connect within %d s", timeout_s);
  if (r < 0) die("comm(mgbe_zc): poll: %s", strerror(errno));
  int c = accept(ls, nullptr, nullptr);
  if (c < 0) die("comm(mgbe_zc): accept: %s", strerror(errno));
  int one = 1;
  setsockopt(c, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
  return c;
}

void send_all(int fd, const void* p, size_t n) {
  const char* c = (const char*)p;
  while (n) {
    ssize_t w = write(fd, c, n);
    if (w < 0 && errno == EINTR) continue;
    if (w <= 0) die("comm(mgbe_zc): socket write: %s", strerror(errno));
    c += w;
    n -= w;
  }
}

void recv_all(int fd, void* p, size_t n) {
  char* c = (char*)p;
  while (n) {
    ssize_t r = read(fd, c, n);
    if (r < 0 && errno == EINTR) continue;
    if (r <= 0) die("comm(mgbe_zc): socket read: %s", r ? strerror(errno) : "peer closed");
    c += r;
    n -= r;
  }
}

// ---------------------------------------------------------------- HostRegion & ARM64 DMA coherency

struct HostRegion {
  void* ptr = nullptr;
  size_t size = 0;
  CUmemGenericAllocationHandle handle = 0;
};

constexpr size_t kCacheLine = 64;

inline void cache_clean_range(const void* ptr, size_t len) {
#if defined(__aarch64__)
  uintptr_t a = (uintptr_t)ptr & ~(kCacheLine - 1);
  const uintptr_t end = (uintptr_t)ptr + len;
  for (; a < end; a += kCacheLine) asm volatile("dc cvac, %0" ::"r"(a) : "memory");
  asm volatile("dsb sy" ::: "memory");
#else
  (void)ptr;
  (void)len;
#endif
}

inline void cache_inval_range(const void* ptr, size_t len) {
#if defined(__aarch64__)
  uintptr_t a = (uintptr_t)ptr & ~(kCacheLine - 1);
  const uintptr_t end = (uintptr_t)ptr + len;
  for (; a < end; a += kCacheLine) asm volatile("dc civac, %0" ::"r"(a) : "memory");
  asm volatile("dsb sy\n\tisb" ::: "memory");
#else
  (void)ptr;
  (void)len;
#endif
}

HostRegion alloc_region(size_t bytes) {
  CUmemAllocationProp prop{};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
  prop.location.id = 0;
  size_t gran = 0;
  CU_CHECK(cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
  HostRegion R;
  R.size = (bytes + gran - 1) / gran * gran;
  CU_CHECK(cuMemCreate(&R.handle, R.size, &prop, 0));
  CUdeviceptr va = 0;
  CU_CHECK(cuMemAddressReserve(&va, R.size, gran, 0, 0));
  CU_CHECK(cuMemMap(va, R.size, 0, R.handle, 0));
  CUmemAccessDesc acc[2]{};
  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  acc[0].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  acc[0].location.id = dev;
  acc[0].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  acc[1].location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
  acc[1].location.id = 0;
  acc[1].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  CU_CHECK(cuMemSetAccess(va, R.size, acc, 2));
  R.ptr = (void*)va;
  memset(R.ptr, 0, R.size);
  // Evict all zeroed lines from CPU cache so subsequent non-snooping MGBE DDP DMA never collides
  // with dirty CPU cache lines.
  cache_inval_range(R.ptr, R.size);
  return R;
}

void free_region(HostRegion& R) {
  if (!R.ptr) return;
  cuMemUnmap((CUdeviceptr)R.ptr, R.size);
  cuMemAddressFree((CUdeviceptr)R.ptr, R.size);
  cuMemRelease(R.handle);
  R = HostRegion{};
}

inline uint64_t now_ns() {
  timespec t;
  clock_gettime(CLOCK_MONOTONIC_RAW, &t);
  return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec;
}

inline uint64_t load_acquire(const uint64_t* p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
inline uint32_t load_relaxed(const uint32_t* p) { return __atomic_load_n(p, __ATOMIC_RELAXED); }
inline void io_fence() { asm volatile("dmb osh" ::: "memory"); }

inline void mmio_w32(volatile uint8_t* base, uint32_t off, uint32_t val) {
  asm volatile("dmb oshst" ::: "memory");
  *(volatile uint32_t*)(base + off) = val;
}

// ---------------------------------------------------------------- MGBE ZC wire protocol (TP=2)

constexpr uint32_t kRingSz = MGBE_ZC_RING_DESC_CNT;
constexpr uint32_t kRingMask = kRingSz - 1U;
constexpr uint32_t kHdrBytes = 64U;
constexpr uint32_t kMaxPayload = 8192U;
constexpr uint32_t kCtrlRxStride = 8448U;     // 64B hdr + up to 8192B eager payload (64B aligned)
constexpr uint32_t kDataRxHdrStride = 256U;   // 64B split header only (8192B payload lands via DDP)
constexpr uint32_t kEagerMaxPerRail = 8192U;  // <= 8 KiB/rail (<= 32 KiB on 4 rails): 1-pkt 0.5-RTT Eager!
constexpr uint32_t kStripeMinBytes = 256U;    // <= 256 B stays on rail 0 (avoids multi-rail wake jitter)
constexpr uint32_t kBulkWinMaxPkts = 1024U;   // 8 MiB DDP window per rail
constexpr uint32_t kBulkBounceWinPkts = 8U;   // 64 KiB bounce window for unaligned dst_off
constexpr uint32_t kDrainBurstPkts = 16U;     // 128 KiB dummy RX drain burst for MTL RX FIFO flush
constexpr uint32_t kFlushPadBytes = 64U;      // 64B cacheline-aligned FlushPad payload
constexpr uint32_t kTxBatchPkts = 32U;
constexpr uint32_t kWireMagic = 0x544D5232U;  // 'TMR2'

// Per-rail DMA pool layout (36 MiB page-aligned, registered independently on /dev/mgbe_zc):
//   [0 .. 256 KiB)              : ctrl_q tx_hdr_pool  (4096 * 64 B)
//   [256 KiB .. 256K + 33 MiB)  : ctrl_q rx_buf_pool  (4096 * 8448 B)
//   [34 MiB .. 34 MiB + 256 K)  : data_q tx_hdr_pool  (4096 * 64 B)
//   [34.5 MiB .. 35.5 MiB)      : data_q rx_hdr_pool  (4096 * 256 B)
//   [35.5 MiB .. 36 MiB)        : bounce ([0..4K) pad, [64K..128K) unaligned RX bounce, [128K..256K) FIFO drain)
constexpr size_t kRailPoolBytes  = 36ULL << 20;
constexpr size_t kCtrlTxOff      = 0ULL;
constexpr size_t kCtrlRxOff      = 256ULL << 10;
constexpr size_t kDataTxOff      = 34ULL << 20;
constexpr size_t kDataRxOff      = (34ULL << 20) + (512ULL << 10);
constexpr size_t kBounceOff      = (35ULL << 20) + (512ULL << 10);
constexpr size_t kUnalignRxOff   = 64ULL << 10;   // offset inside bounce
constexpr size_t kDrainRxOff     = 128ULL << 10;  // offset inside bounce (16 * 8 KiB)

enum WireOp : uint8_t {
  kWireHello       = 0x01,
  kWireHelloAck    = 0x02,
  kWireEager       = 0x10,
  kWireRts         = 0x11,
  kWireCts         = 0x12,
  kWireBulkData    = 0x13,
  kWireAck         = 0x14,
  kWireNack        = 0x15,  // RX -> TX: stop TX window & reply kWireFlushAck once data_q TX ring drains
  kWireFlushPad    = 0x16,  // TX -> RX (data_q): 64B pad packet to consume exact remaining RX descriptors
  kWireAckQuery    = 0x17,
  kWireFlushAck    = 0x18,  // TX -> RX (ctrl_q): data_q TX ring is 100% drained & quiescent
  kWireFlushPadReq = 0x19,  // RX -> TX (ctrl_q): send win_pkts FlushPads (deduped by cts_gen, psn=pad_gen)
};

enum RxBulkState : uint8_t {
  kRxNormal      = 0,  // Normal DDP window RX
  kRxWaitQuiesce = 1,  // Sent kWireNack; draining in-flight packets until TX sends kWireFlushAck
  kRxDrainFifo   = 2,  // TX quiescent; draining hardware MTL RX FIFO into scratch bounce until quiet
  kRxPadFlush    = 3,  // Wire & MTL FIFO empty; flushing exact hw_rx_posted() descriptors via FlushPad
};

struct __attribute__((packed)) Tp2WireHdr {
  uint8_t  dst_mac[6];      // 0..5
  uint8_t  src_mac[6];      // 6..11
  uint16_t ethertype_be;    // 12..13
  uint8_t  opcode;          // 14
  uint8_t  flag_mask;       // 15 : bitmask of WaitFlags [0..5] to release upon msg completion
  uint8_t  slot_idx;        // 16 : collective slot (coll_seq % kSlots)
  uint8_t  op_kind;         // 17 : kOpAllExchange or kOpReduceScatter (or src_rank in Hello)
  uint64_t msg_seq;         // 18..25 : strictly sequential per rail (1, 2, 3, ...)
  uint64_t coll_seq;        // 26..33 : collective sequence number written to Flag::seq
  uint32_t nbytes;          // 34..37 : collective f->nbytes
  uint64_t dst_off;         // 38..45 : byte offset in receiver HostRegion
  uint32_t slice_len;       // 46..49 : total bytes transferred in this rail msg_seq
  uint32_t psn;             // 50..53 : pkt idx in window (or win_start in CTS/NACK, or src_port in Hello)
  uint16_t win_pkts;        // 54..55 : pkt count (1 in Eager, win_cnt in CTS, flush in NACK)
  uint16_t payload_len;     // 56..57 : payload bytes in this packet (0..8192)
  uint16_t cts_gen;         // 58..59 : CTS generation counter
  uint32_t magic;           // 60..63 : kWireMagic
};
static_assert(sizeof(Tp2WireHdr) == 64, "Tp2WireHdr must be 64 bytes");

struct ZcQueue {
  uint32_t port = 0, qidx = 0, hw_chan = 0, sph_mode = 0;
  uint64_t tx_ring_iova = 0, rx_ring_iova = 0;
  mgbe_hw_desc* tx_ring = nullptr;
  mgbe_hw_desc* rx_ring = nullptr;
  volatile uint8_t* reg_page = nullptr;
  volatile uint8_t* ch_reg = nullptr;
  uint32_t tx_prod = 0, tx_cons = 0, rx_prod = 0, rx_cons = 0;
  uint8_t* tx_hdr_pool = nullptr;
  uint64_t tx_hdr_iova = 0;
  uint8_t* rx_buf_pool = nullptr;
  uint64_t rx_buf_iova = 0;
  uint32_t rx_stride = 0;
  uint8_t tx_desc_cnt[kRingSz]{};
};

struct alignas(64) RailDispatch {
  uint64_t coll_seq = 0;
  uint64_t src_off = 0;
  uint64_t dst_off = 0;
  uint32_t nbytes = 0;
  uint32_t len = 0;
  uint8_t  op_kind = 0;
  uint8_t  slot_idx = 0;
  uint8_t  flag_mask = 0;
};

struct alignas(64) RailChan {
  static constexpr size_t kQSize = 64;  // power of 2
  static constexpr size_t kQMask = kQSize - 1;

  bool active = false;
  int rail_idx = 0;
  uint32_t port = 0;
  uint8_t local_mac[6]{};
  uint8_t peer_mac[6]{};
  uint64_t region_iova = 0;
  void* pool_va = nullptr;
  uint32_t pool_mr_id = 0;
  uint64_t pool_iova = 0;
  uint8_t* bounce_va = nullptr;
  uint64_t bounce_iova = 0;

  ZcQueue ctrl_q;
  ZcQueue data_q;

  // Lock-free SPSC dispatch queue from coordinator (rail 0) -> this rail thread
  RailDispatch q[kQSize]{};
  alignas(64) std::atomic<uint64_t> q_prod{0};
  alignas(64) std::atomic<uint64_t> q_cons{0};
  // Highest coll_seq whose TX on each slot [0..kSlots-1] has been ACKed by peer
  alignas(64) std::atomic<uint64_t> slot_acked[kSlots]{};

  uint64_t next_tx_msg_seq = 1;
  uint64_t cur_tx_msg_seq = 0;
  RailDispatch cur_job{};

  // Active TX state
  bool tx_in_progress = false;
  bool tx_is_eager = false;
  bool tx_sent_all = false;
  bool tx_quiesce_pending = false;
  uint32_t tx_total_pkts = 0;
  uint32_t tx_win_start = 0;
  uint32_t tx_win_rem = 0;
  uint32_t tx_win_idx = 0;
  uint16_t tx_last_cts_gen = 0;
  uint16_t tx_quiesce_cts_gen = 0;
  uint32_t tx_quiesce_gen = 0;
  uint16_t tx_last_pad_cts_gen = 0;
  uint32_t tx_last_pad_gen = 0;
  uint64_t tx_last_send_ns = 0;
  uint64_t tx_done_send_ns = 0;

  // Active RX state
  uint64_t rx_expected_msg_seq = 1;
  bool rx_bulk_active = false;
  bool rx_bulk_use_bounce = false;
  bool rx_gap = false;
  bool rx_fifo_probed = false;
  RxBulkState rx_state = kRxNormal;
  Tp2WireHdr rx_rts{};
  uint32_t rx_total_pkts = 0;
  uint32_t rx_base_pkt = 0;
  uint32_t rx_win_cnt = 0;
  uint32_t rx_got = 0;
  uint32_t rx_good = 0;
  uint32_t rx_quiesce_gen = 0;
  uint32_t rx_pad_gen = 0;
  uint16_t rx_cts_gen = 0;
  uint16_t rx_cts_retries = 0;
  uint64_t rx_last_ns = 0;
  uint64_t rx_flush_ns = 0;
  uint64_t rx_drain_quiet_ns = 0;

  bool has_stashed_cts = false;
  Tp2WireHdr stashed_cts{};

  // Per-rail stats (atomic or read at exit)
  uint64_t stat_posts = 0;
  uint64_t stat_retries = 0;
  uint64_t stat_retrans = 0;
  uint64_t stat_eager = 0;
  uint64_t stat_ddp = 0;
  uint64_t stat_nacks = 0;
  uint64_t stat_flushes = 0;
  uint64_t stat_ctxt = 0;
  uint64_t fault_rng = 0x9E3779B97F4A7C15ULL;
};

inline bool fault_should_drop(RailChan& ch, uint32_t every) {
  if (__builtin_expect(every == 0, 1)) return false;
  ch.fault_rng = ch.fault_rng * 6364136223846793005ULL + 1442695040888963407ULL;
  return ((uint32_t)(ch.fault_rng >> 33) % every) == 0U;
}

inline uint32_t hw_rx_posted(const RailChan& ch) { return ch.data_q.rx_prod - ch.data_q.rx_cons; }

void reclaim_tx(ZcQueue& q) {
  while (q.tx_cons != q.tx_prod) {
    const uint32_t c0 = q.tx_cons & kRingMask;
    const uint32_t cnt = q.tx_desc_cnt[c0];
    const uint32_t last = (q.tx_cons + cnt - 1U) & kRingMask;
    if (__atomic_load_n(&q.tx_ring[last].d3, __ATOMIC_ACQUIRE) & MGBE_DESC_OWN) break;
    q.tx_cons += cnt;
  }
}

void send_ctrl_hdr(RailChan& ch, const Tp2WireHdr& in) {
  ZcQueue& q = ch.ctrl_q;
  while ((q.tx_prod - q.tx_cons) >= (kRingSz - 8U)) {
    reclaim_tx(q);
    ch.stat_retries++;
  }
  const uint32_t idx = q.tx_prod & kRingMask;
  Tp2WireHdr* h = (Tp2WireHdr*)(q.tx_hdr_pool + (size_t)idx * kHdrBytes);
  *h = in;
  memcpy(h->dst_mac, ch.peer_mac, 6);
  memcpy(h->src_mac, ch.local_mac, 6);
  h->ethertype_be = htons(MGBE_ZC_ETHTYPE_CTRL);
  h->magic = kWireMagic;
  cache_clean_range(h, kHdrBytes);

  const uint64_t hiova = q.tx_hdr_iova + (uint64_t)idx * kHdrBytes;
  q.tx_desc_cnt[idx] = 1;
  q.tx_ring[idx].d0 = (uint32_t)hiova;
  q.tx_ring[idx].d1 = (uint32_t)(hiova >> 32);
  q.tx_ring[idx].d2 = kHdrBytes;
  asm volatile("dsb sy" ::: "memory");
  __atomic_store_n(&q.tx_ring[idx].d3, MGBE_DESC_OWN | MGBE_DESC_FD | MGBE_DESC_LD | kHdrBytes, __ATOMIC_RELEASE);

  q.tx_prod++;
  const uint32_t tail = q.tx_prod & kRingMask;
  mmio_w32(q.ch_reg, MGBE_CH_TDTLP, (uint32_t)(q.tx_ring_iova + (uint64_t)tail * 16ULL));
  ch.stat_posts++;
}

void send_gather_pkt(RailChan& ch, ZcQueue& q, uint16_t ethertype, const Tp2WireHdr& in,
                     uint64_t src_iova, uint16_t plen, bool ring_db) {
  if (plen == 0) {
    Tp2WireHdr h0 = in;
    h0.payload_len = 0;
    send_ctrl_hdr(ch, h0);
    return;
  }
  while ((q.tx_prod - q.tx_cons) >= (kRingSz - 8U)) {
    reclaim_tx(q);
    ch.stat_retries++;
  }
  const uint32_t i0 = q.tx_prod & kRingMask;
  const uint32_t i1 = (q.tx_prod + 1U) & kRingMask;

  Tp2WireHdr* h = (Tp2WireHdr*)(q.tx_hdr_pool + (size_t)i0 * kHdrBytes);
  *h = in;
  memcpy(h->dst_mac, ch.peer_mac, 6);
  memcpy(h->src_mac, ch.local_mac, 6);
  h->ethertype_be = htons(ethertype);
  h->payload_len = plen;
  h->magic = kWireMagic;
  cache_clean_range(h, kHdrBytes);

  q.tx_desc_cnt[i0] = 2;
  q.tx_ring[i1].d0 = (uint32_t)src_iova;
  q.tx_ring[i1].d1 = (uint32_t)(src_iova >> 32);
  q.tx_ring[i1].d2 = plen & MGBE_TDES2_B1L_MASK;
  q.tx_ring[i1].d3 = MGBE_DESC_OWN | MGBE_DESC_LD;
  asm volatile("dmb oshst" ::: "memory");

  const uint64_t hiova = q.tx_hdr_iova + (uint64_t)i0 * kHdrBytes;
  q.tx_ring[i0].d0 = (uint32_t)hiova;
  q.tx_ring[i0].d1 = (uint32_t)(hiova >> 32);
  q.tx_ring[i0].d2 = kHdrBytes;
  asm volatile("dsb sy" ::: "memory");
  __atomic_store_n(&q.tx_ring[i0].d3,
                   MGBE_DESC_OWN | MGBE_DESC_FD | ((kHdrBytes + plen) & MGBE_TDES3_FL_MASK),
                   __ATOMIC_RELEASE);

  q.tx_prod += 2U;
  if (ring_db) {
    const uint32_t tail = q.tx_prod & kRingMask;
    mmio_w32(q.ch_reg, MGBE_CH_TDTLP, (uint32_t)(q.tx_ring_iova + (uint64_t)tail * 16ULL));
    ch.stat_posts++;
  }
}

bool ctrl_peek(RailChan& ch, const Tp2WireHdr** out_hdr, const uint8_t** out_payload, bool* out_valid) {
  ZcQueue& q = ch.ctrl_q;
  const uint32_t idx = q.rx_cons & kRingMask;
  const uint32_t d3 = __atomic_load_n(&q.rx_ring[idx].d3, __ATOMIC_ACQUIRE);
  if (d3 & MGBE_DESC_OWN) return false;

  const uint8_t* slot_va = q.rx_buf_pool + (size_t)idx * q.rx_stride;
  const uint32_t wire_len = d3 & MGBE_RDES3_PL_MASK;
  const size_t inv_len = std::min<size_t>(q.rx_stride, std::max<size_t>(kHdrBytes, wire_len));
  cache_inval_range(slot_va, inv_len);

  const Tp2WireHdr* h = (const Tp2WireHdr*)slot_va;
  *out_valid = !(d3 & MGBE_RDES3_ES_MGBE) && !(d3 & MGBE_DESC_CTXT) &&
               (wire_len >= kHdrBytes) && (h->magic == kWireMagic) &&
               (wire_len >= kHdrBytes + h->payload_len);
  *out_hdr = h;
  *out_payload = slot_va + kHdrBytes;
  return true;
}

void ctrl_consume(RailChan& ch, uint32_t consumed_len) {
  ZcQueue& q = ch.ctrl_q;
  const uint32_t idx = q.rx_cons & kRingMask;
  const size_t inv_len = std::min<size_t>(q.rx_stride, std::max<size_t>(kHdrBytes, consumed_len));
  cache_inval_range(q.rx_buf_pool + (size_t)idx * q.rx_stride, inv_len);
  q.rx_ring[idx].d3 = 0;

  const uint32_t refill = q.rx_prod & kRingMask;
  const uint64_t b = q.rx_buf_iova + (uint64_t)refill * q.rx_stride;
  q.rx_ring[refill].d0 = (uint32_t)b;
  q.rx_ring[refill].d1 = (uint32_t)(b >> 32);
  q.rx_ring[refill].d2 = 0;
  asm volatile("dsb sy" ::: "memory");
  __atomic_store_n(&q.rx_ring[refill].d3, MGBE_DESC_OWN, __ATOMIC_RELEASE);

  q.rx_cons++;
  q.rx_prod++;
  const uint32_t tail = q.rx_prod & kRingMask;
  mmio_w32(q.ch_reg, MGBE_CH_RDTLP, (uint32_t)(q.rx_ring_iova + (uint64_t)tail * 16ULL));
}

void data_post_rx_ddp(RailChan& ch, uint64_t dst_iova, uint32_t num_pkts) {
  ZcQueue& q = ch.data_q;
  for (uint32_t k = 0; k < num_pkts; k++) {
    const uint32_t idx = q.rx_prod & kRingMask;
    cache_inval_range(q.rx_buf_pool + (size_t)idx * q.rx_stride, kHdrBytes);
    const uint64_t hiova = q.rx_buf_iova + (uint64_t)idx * q.rx_stride;
    const uint64_t piova = dst_iova + (uint64_t)k * kMaxPayload;
    q.rx_ring[idx].d0 = (uint32_t)hiova;
    q.rx_ring[idx].d1 = (uint32_t)(hiova >> 32);
    q.rx_ring[idx].d2 = (uint32_t)piova;
    asm volatile("dmb oshst" ::: "memory");
    __atomic_store_n(&q.rx_ring[idx].d3, ((uint32_t)(piova >> 32) & 0xFFFFU) | MGBE_DESC_OWN, __ATOMIC_RELEASE);
    q.rx_prod++;
  }
  const uint32_t tail = q.rx_prod & kRingMask;
  q.rx_ring[tail].d3 = 0;
  mmio_w32(q.ch_reg, MGBE_CH_RDTLP, (uint32_t)(q.rx_ring_iova + (uint64_t)tail * 16ULL));
}

struct DataComp {
  const Tp2WireHdr* hdr;
  uint32_t payload_len;
  bool err;
};

int data_poll_rx(RailChan& ch, DataComp* comp, int max_comp) {
  ZcQueue& q = ch.data_q;
  int n = 0;
  while (n < max_comp && q.rx_cons != q.rx_prod) {
    const uint32_t idx = q.rx_cons & kRingMask;
    const uint32_t d3 = __atomic_load_n(&q.rx_ring[idx].d3, __ATOMIC_ACQUIRE);
    if (d3 & MGBE_DESC_OWN) break;
    q.rx_cons++;
    if (d3 & MGBE_DESC_CTXT) {
      ch.stat_ctxt++;
      continue;
    }
    const uint8_t* hva = q.rx_buf_pool + (size_t)idx * q.rx_stride;
    cache_inval_range(hva, kHdrBytes);
    const Tp2WireHdr* h = (const Tp2WireHdr*)hva;
    const uint32_t wire_pl = d3 & MGBE_RDES3_PL_MASK;
    comp[n].hdr = h;
    comp[n].payload_len = (wire_pl >= kHdrBytes) ? (wire_pl - kHdrBytes) : 0U;
    comp[n].err = (d3 & MGBE_RDES3_ES_MGBE) || (h->magic != kWireMagic);
    n++;
  }
  return n;
}

std::vector<uint32_t> parse_ports(const std::string& spec) {
  std::vector<uint32_t> out;
  size_t i = 0;
  while (i < spec.size()) {
    size_t j = spec.find(',', i);
    if (j == std::string::npos) j = spec.size();
    std::string tok = spec.substr(i, j - i);
    if (!tok.empty()) {
      char* end = nullptr;
      long p = std::strtol(tok.c_str(), &end, 10);
      if (*end || p < 0 || p >= (long)MGBE_ZC_MAX_PORTS)
        die("comm(mgbe_zc): bad port '%s' in MGBE_PORTS='%s'", tok.c_str(), spec.c_str());
      if (std::find(out.begin(), out.end(), (uint32_t)p) == out.end()) out.push_back((uint32_t)p);
    }
    i = j + 1;
  }
  if (out.empty()) die("comm(mgbe_zc): empty MGBE_PORTS");
  return out;
}

struct MgbeBootstrapInfo {
  int32_t rank;
  int32_t world;
  int32_t cap;
  uint32_t num_rails;
  uint32_t ports[MGBE_ZC_MAX_PORTS];
  uint8_t mac[MGBE_ZC_MAX_PORTS][6];
};

// ---------------------------------------------------------------- MgbeTp2Backend

class MgbeTp2Backend final : public Ring::Backend {
 public:
  explicit MgbeTp2Backend(const Options& o);
  ~MgbeTp2Backend() override;

  int rank() const override { return rank_; }
  int world() const override { return 2; }
  const DevChannel& dev() const override { return dev_; }
  ProxyStats stats() const override;
  const TraceRec* trace() const override { return tr_.empty() ? nullptr : tr_.data(); }
  std::string describe() const override;
  void barrier() override;
  void allgather_host(const void* mine, void* all, size_t n) override;

 private:
  Options opt_;
  const Fleet* F_ = nullptr;
  int rank_ = 0;
  int peer_ = 1;
  Layout2 L_;
  HostRegion region_;
  uint8_t* base_ = nullptr;

  int zc_fd_ = -1;
  uint32_t region_mr_id_ = 0;
  uint64_t region_iova_[MGBE_ZC_MAX_PORTS]{};

  RailChan rails_[MGBE_ZC_MAX_PORTS];
  int num_rails_ = 0;

  int sock_peer_ = -1;
  int sock_listen_ = -1;

  DevChannel dev_{};
  unsigned long long* d_seq_ = nullptr;
  unsigned int* d_counters_ = nullptr;

  std::thread workers_[MGBE_ZC_MAX_PORTS];
  std::atomic<bool> stop_{false};

  uint64_t next_post_ = 1;
  uint64_t total_posted_ = 0;
  std::vector<TraceRec> tr_;
  uint64_t next_arrival_ = 1;
  uint32_t fault_every_ = 0;  // test-only fault injection (DSGB10_MGBE_FAULT_EVERY)

  Flag* flag(int p, int k) { return (Flag*)(base_ + L_.flag(p, k)); }

  void setup_rail(RailChan& ch, int rail_idx, uint32_t port, const uint8_t peer_mac[6]);
  void close_rail(RailChan& ch);
  void open_and_bootstrap();
  void verify_l2_hello();
  void dispatch_collective(uint64_t seq, uint32_t n, uint32_t op);
  void post_bulk_rx_window(RailChan& ch, uint64_t now);
  void start_rx_quiesce(RailChan& ch, uint64_t now);
  void complete_rx_msg(RailChan& ch, uint64_t msg_seq, uint64_t coll_seq, uint32_t nbytes,
                       uint8_t op_kind, uint8_t slot_idx, uint8_t flag_mask);
  bool step_rail(RailChan& ch);
  void worker_loop(int rail_idx);
};

void MgbeTp2Backend::setup_rail(RailChan& ch, int rail_idx, uint32_t port, const uint8_t peer_mac[6]) {
  mgbe_zc_port_info pi{};
  pi.port = port;
  if (ioctl(zc_fd_, MGBE_ZC_IOC_PORT_INFO, &pi) < 0 || !pi.present)
    die("comm(mgbe_zc): rank %d port %u (mgbe%u_0) not present in /dev/mgbe_zc", rank_, port, port);
  if (!pi.link_up)
    die("comm(mgbe_zc): rank %d port %u (%s) link is down", rank_, port, pi.ifname);
  if (!pi.sph_supported)
    die("comm(mgbe_zc): rank %d port %u (%s) does not support SPH", rank_, port, pi.ifname);

  ch.active = true;
  ch.rail_idx = rail_idx;
  ch.port = port;
  memcpy(ch.local_mac, pi.mac, 6);
  memcpy(ch.peer_mac, peer_mac, 6);
  ch.region_iova = region_iova_[port];

  ch.pool_va = mmap(nullptr, kRailPoolBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_POPULATE, -1, 0);
  if (ch.pool_va == MAP_FAILED) die("comm(mgbe_zc): mmap rail %d pool failed: %s", rail_idx, strerror(errno));
  madvise(ch.pool_va, kRailPoolBytes, MADV_HUGEPAGE);
  memset(ch.pool_va, 0, kRailPoolBytes);
  cache_inval_range(ch.pool_va, kRailPoolBytes);

  mgbe_zc_mr_req preq{};
  preq.va = (uint64_t)ch.pool_va;
  preq.len = kRailPoolBytes;
  preq.dmabuf_fd = -1;
  if (ioctl(zc_fd_, MGBE_ZC_IOC_REG_MR, &preq) < 0)
    die("comm(mgbe_zc): rank %d rail %d REG_MR(pool %zu B) failed: %s", rank_, rail_idx, kRailPoolBytes, strerror(errno));
  ch.pool_mr_id = preq.mr_id;
  ch.pool_iova = preq.iova[port];

  uint8_t* pva = (uint8_t*)ch.pool_va;
  ch.bounce_va = pva + kBounceOff;
  ch.bounce_iova = ch.pool_iova + kBounceOff;

  auto init_q = [&](uint32_t qidx, uint32_t sph, uint8_t* tx_va, uint64_t tx_iova,
                    uint8_t* rx_va, uint64_t rx_iova, uint32_t rx_stride, uint32_t hw_rbsz, ZcQueue& q) {
    q.port = port;
    q.qidx = qidx;
    q.sph_mode = sph;
    q.tx_hdr_pool = tx_va;
    q.tx_hdr_iova = tx_iova;
    q.rx_buf_pool = rx_va;
    q.rx_buf_iova = rx_iova;
    q.rx_stride = rx_stride;

    mgbe_zc_queue_alloc qa{};
    qa.port = port;
    qa.qidx = qidx;
    if (ioctl(zc_fd_, MGBE_ZC_IOC_QUEUE_ALLOC, &qa) < 0)
      die("comm(mgbe_zc): rank %d port %u qidx %u QUEUE_ALLOC: %s", rank_, port, qidx, strerror(errno));
    q.hw_chan = qa.hw_chan;
    q.tx_ring_iova = qa.tx_ring_iova;
    q.rx_ring_iova = qa.rx_ring_iova;

    q.tx_ring = (mgbe_hw_desc*)mmap(nullptr, MGBE_ZC_RING_BYTES, PROT_READ | PROT_WRITE, MAP_SHARED, zc_fd_, qa.mmap_tx_off);
    q.rx_ring = (mgbe_hw_desc*)mmap(nullptr, MGBE_ZC_RING_BYTES, PROT_READ | PROT_WRITE, MAP_SHARED, zc_fd_, qa.mmap_rx_off);
    q.reg_page = (volatile uint8_t*)mmap(nullptr, MGBE_ZC_REG_MAP_BYTES, PROT_READ | PROT_WRITE, MAP_SHARED, zc_fd_, qa.mmap_reg_off);
    if (q.tx_ring == MAP_FAILED || q.rx_ring == MAP_FAILED || q.reg_page == MAP_FAILED)
      die("comm(mgbe_zc): rank %d port %u qidx %u mmap rings failed", rank_, port, qidx);
    q.ch_reg = q.reg_page + qa.ch_reg_off;

    uint32_t init_tail = 0;
    if (sph == 0) {
      for (uint32_t i = 0; i < kRingSz - 1U; i++) {
        const uint64_t b = q.rx_buf_iova + (uint64_t)i * q.rx_stride;
        q.rx_ring[i].d0 = (uint32_t)b;
        q.rx_ring[i].d1 = (uint32_t)(b >> 32);
        q.rx_ring[i].d2 = 0;
        q.rx_ring[i].d3 = MGBE_DESC_OWN;
      }
      q.rx_ring[kRingSz - 1U].d3 = 0;
      q.rx_prod = kRingSz - 1U;
      q.rx_cons = 0;
      init_tail = kRingSz - 1U;
    } else {
      q.rx_prod = 0;
      q.rx_cons = 0;
      init_tail = 0;
    }
    asm volatile("dsb sy" ::: "memory");

    mgbe_zc_queue_start qs{};
    qs.port = port;
    qs.qidx = qidx;
    qs.rx_buf_size = hw_rbsz;
    qs.sph_enable = sph;
    qs.sph_split_bytes = sph ? kHdrBytes : 0;
    qs.init_rx_tail_idx = init_tail;
    if (ioctl(zc_fd_, MGBE_ZC_IOC_QUEUE_START, &qs) < 0)
      die("comm(mgbe_zc): rank %d port %u qidx %u QUEUE_START: %s", rank_, port, qidx, strerror(errno));
  };

  init_q(0, 0, pva + kCtrlTxOff, ch.pool_iova + kCtrlTxOff,
         pva + kCtrlRxOff, ch.pool_iova + kCtrlRxOff, kCtrlRxStride, 9216, ch.ctrl_q);
  init_q(1, 1, pva + kDataTxOff, ch.pool_iova + kDataTxOff,
         pva + kDataRxOff, ch.pool_iova + kDataRxOff, kDataRxHdrStride, 9216, ch.data_q);
}

void MgbeTp2Backend::close_rail(RailChan& ch) {
  if (!ch.active) return;
  ZcQueue* qs[2] = {&ch.ctrl_q, &ch.data_q};
  for (int i = 0; i < 2; i++) {
    if (qs[i]->tx_ring && qs[i]->tx_ring != MAP_FAILED) {
      mgbe_zc_queue_stop sp{ch.port, (uint32_t)i};
      ioctl(zc_fd_, MGBE_ZC_IOC_QUEUE_STOP, &sp);
      munmap(qs[i]->tx_ring, MGBE_ZC_RING_BYTES);
    }
    if (qs[i]->rx_ring && qs[i]->rx_ring != MAP_FAILED) munmap(qs[i]->rx_ring, MGBE_ZC_RING_BYTES);
    if (qs[i]->reg_page && qs[i]->reg_page != MAP_FAILED) munmap((void*)qs[i]->reg_page, MGBE_ZC_REG_MAP_BYTES);
  }
  if (ch.pool_mr_id && zc_fd_ >= 0) {
    ioctl(zc_fd_, MGBE_ZC_IOC_DEREG_MR, &ch.pool_mr_id);
    ch.pool_mr_id = 0;
  }
  if (ch.pool_va && ch.pool_va != MAP_FAILED) {
    munmap(ch.pool_va, kRailPoolBytes);
    ch.pool_va = nullptr;
  }
  ch.active = false;
}

void MgbeTp2Backend::verify_l2_hello() {
  bool got_hello[MGBE_ZC_MAX_PORTS]{};
  bool got_ack[MGBE_ZC_MAX_PORTS]{};
  const uint64_t deadline = now_ns() + (uint64_t)opt_.bootstrap_timeout_s * 1000000000ull;
  uint64_t last_send = 0;

  while (true) {
    bool all_ok = true;
    for (int i = 0; i < num_rails_; i++) {
      if (!got_hello[i] || !got_ack[i]) all_ok = false;
    }
    if (all_ok) break;
    const uint64_t t = now_ns();
    if (t > deadline) die("comm(mgbe_zc): rank %d L2 handshake timed out across %d rails", rank_, num_rails_);

    if (t - last_send > 5000000ull) {
      for (int i = 0; i < num_rails_; i++) {
        if (!got_ack[i]) {
          Tp2WireHdr h{};
          h.opcode = kWireHello;
          h.op_kind = (uint8_t)rank_;
          h.psn = rails_[i].port;
          send_ctrl_hdr(rails_[i], h);
        }
      }
      last_send = t;
    }

    for (int i = 0; i < num_rails_; i++) {
      RailChan& ch = rails_[i];
      const Tp2WireHdr* hdr = nullptr;
      const uint8_t* payload = nullptr;
      bool valid = false;
      while (ctrl_peek(ch, &hdr, &payload, &valid)) {
        const uint32_t clen = valid ? (kHdrBytes + hdr->payload_len) : kHdrBytes;
        if (valid) {
          if (hdr->opcode == kWireHello && hdr->op_kind == (uint8_t)peer_) {
            got_hello[i] = true;
            Tp2WireHdr ack{};
            ack.opcode = kWireHelloAck;
            ack.op_kind = (uint8_t)rank_;
            ack.psn = ch.port;
            send_ctrl_hdr(ch, ack);
          } else if (hdr->opcode == kWireHelloAck && hdr->op_kind == (uint8_t)peer_) {
            got_ack[i] = true;
          }
        }
        ctrl_consume(ch, clen);
      }
      reclaim_tx(ch.ctrl_q);
    }
    usleep(200);
  }
}

void MgbeTp2Backend::open_and_bootstrap() {
  zc_fd_ = open(MGBE_ZC_DEV_PATH, O_RDWR | O_CLOEXEC);
  if (zc_fd_ < 0)
    die("comm(mgbe_zc): rank %d cannot open %s: %s (load mgbe_zc.ko with ctrl_chan=4 data_chan=5 frp=1)",
        rank_, MGBE_ZC_DEV_PATH, strerror(errno));

  mgbe_zc_mr_req mreq{};
  mreq.va = (uint64_t)region_.ptr;
  mreq.len = region_.size;
  mreq.dmabuf_fd = -1;
  if (ioctl(zc_fd_, MGBE_ZC_IOC_REG_MR, &mreq) < 0)
    die("comm(mgbe_zc): rank %d REG_MR(HostRegion %zu B) failed: %s", rank_, region_.size, strerror(errno));
  region_mr_id_ = mreq.mr_id;
  for (uint32_t p = 0; p < MGBE_ZC_MAX_PORTS; p++) region_iova_[p] = mreq.iova[p];

  std::string port_spec = opt_.mgbe_ports;
  if (port_spec.empty()) {
    const char* env_p = std::getenv("DSGB10_MGBE_PORTS");
    port_spec = (env_p && *env_p) ? env_p : (F_ ? F_->mgbe_ports : "0,1,2,3");
  }
  std::vector<uint32_t> ports = parse_ports(port_spec);
  num_rails_ = (int)ports.size();

  MgbeBootstrapInfo mine{};
  mine.rank = rank_;
  mine.world = 2;
  mine.cap = (int32_t)L_.cap;
  mine.num_rails = (uint32_t)num_rails_;
  for (int i = 0; i < num_rails_; i++) {
    mgbe_zc_port_info pi{};
    pi.port = ports[i];
    if (ioctl(zc_fd_, MGBE_ZC_IOC_PORT_INFO, &pi) < 0 || !pi.present || !pi.link_up)
      die("comm(mgbe_zc): rank %d port %u (mgbe%u_0) not present or link down", rank_, ports[i], ports[i]);
    mine.ports[i] = ports[i];
    memcpy(mine.mac[i], pi.mac, 6);
  }

  // TCP bootstrap between rank 0 and rank 1 (rank 0 listens on RANK0_PREV_IP0:port, rank 1 connects)
  const std::string& r0_ip = F_->rank[0].prev_ip[0];
  if (rank_ == 0) {
    sock_listen_ = tcp_listen(r0_ip.c_str(), opt_.port);
    sock_peer_ = tcp_accept(sock_listen_, opt_.bootstrap_timeout_s);
  } else {
    sock_peer_ = tcp_connect(r0_ip.c_str(), opt_.port, opt_.bootstrap_timeout_s);
  }

  MgbeBootstrapInfo theirs{};
  if (rank_ == 0) {
    send_all(sock_peer_, &mine, sizeof mine);
    recv_all(sock_peer_, &theirs, sizeof theirs);
  } else {
    recv_all(sock_peer_, &theirs, sizeof theirs);
    send_all(sock_peer_, &mine, sizeof mine);
  }
  if (theirs.rank != peer_) die("comm(mgbe_zc): peer rank mismatch (got %d, want %d)", theirs.rank, peer_);
  if (theirs.world != 2) die("comm(mgbe_zc): peer world mismatch (got %d, want 2)", theirs.world);
  if (theirs.cap != mine.cap) die("comm(mgbe_zc): ranks disagree on cap (%d vs %d)", theirs.cap, mine.cap);
  if (theirs.num_rails != mine.num_rails)
    die("comm(mgbe_zc): ranks disagree on MGBE_PORTS count (%u vs %u)", theirs.num_rails, mine.num_rails);

  for (int i = 0; i < num_rails_; i++) {
    setup_rail(rails_[i], i, ports[i], theirs.mac[i]);
  }
  barrier();
  verify_l2_hello();
}

MgbeTp2Backend::MgbeTp2Backend(const Options& o) : opt_(o) {
  F_ = &fleet(o.fleet);
  if (o.rank >= 2) die("comm(mgbe_zc): rank %d out of range for TP=2", o.rank);
  rank_ = o.rank >= 0 ? o.rank : rank_from_hostname(o.fleet);
  if (rank_ < 0 || rank_ >= 2) {
    char h[256] = {0};
    gethostname(h, sizeof h - 1);
    die("comm(mgbe_zc): host %s is not RANK0/RANK1 in %s (or pass --rank 0|1)", h, F_->file.c_str());
  }
  peer_ = 1 - rank_;

  CUDA_CHECK(cudaFree(nullptr));
  CU_CHECK(cuInit(0));
  L_ = make_layout2(o.cap);
  region_ = alloc_region(L_.total);
  base_ = (uint8_t*)region_.ptr;

  open_and_bootstrap();

  CUDA_CHECK(cudaMalloc(&d_seq_, 2 * sizeof(unsigned long long)));
  CUDA_CHECK(cudaMalloc(&d_counters_, 2 * sizeof(unsigned int)));
  CUDA_CHECK(cudaMemset(d_seq_, 0, 2 * sizeof(unsigned long long)));
  CUDA_CHECK(cudaMemset(d_counters_, 0, 2 * sizeof(unsigned int)));

  dev_.rank = rank_;
  dev_.world = 2;
  dev_.cap = (uint32_t)L_.cap;
  for (int p = 0; p < kSlots; p++) {
    dev_.src[p][rank_] = base_ + L_.send[p];
    dev_.src[p][peer_] = base_ + L_.peer[p];
    for (int k = 2; k < kRanks; k++) dev_.src[p][k] = nullptr;
    dev_.wait[p][kWaitPrevA] = flag(p, kFromPrevA);
    dev_.wait[p][kWaitPrevB] = flag(p, kFromPrevB);
    dev_.wait[p][kWaitNextA] = flag(p, kFromNextA);
    dev_.wait[p][kWaitNextB] = flag(p, kFromNextB);
    dev_.wait[p][kWaitOpp0] = flag(p, kOpp0);
    dev_.wait[p][kWaitOpp1] = flag(p, kOpp1);
    dev_.post[p] = flag(p, kPost);
  }
  dev_.seq = d_seq_;
  dev_.ready = d_seq_ + 1;
  dev_.arrive = d_counters_;
  dev_.depart = d_counters_ + 1;

  tr_.assign(o.trace > 0 ? o.trace + 2 : 0, TraceRec{});
  if (const char* fe = std::getenv("DSGB10_MGBE_FAULT_EVERY")) {
    long v = std::strtol(fe, nullptr, 10);
    if (v > 0) fault_every_ = (uint32_t)v;
  }
  barrier();

  const long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
  for (int r = 0; r < num_rails_; r++) {
    workers_[r] = std::thread([this, r, ncpu] {
      if (opt_.proxy_cpu >= 0) {
        int cpu = opt_.proxy_cpu + r;
        if (ncpu > 0 && cpu >= ncpu) cpu %= (int)ncpu;
        cpu_set_t cs;
        CPU_ZERO(&cs);
        CPU_SET(cpu, &cs);
        pthread_setaffinity_np(pthread_self(), sizeof cs, &cs);
      }
      worker_loop(r);
    });
  }
  barrier();

  if (o.verbose) {
    std::fprintf(stderr,
                 "comm(mgbe_zc): rank %d/2 (%s) up, region %zu B, cap %zu B, %d x 25GbE zero-copy rails (vdma %u/%u)\n",
                 rank_, F_->rank[rank_].name.c_str(), region_.size, L_.cap, num_rails_,
                 rails_[0].ctrl_q.hw_chan, rails_[0].data_q.hw_chan);
  }
}

MgbeTp2Backend::~MgbeTp2Backend() {
  barrier();
  stop_.store(true, std::memory_order_release);
  for (int r = 0; r < num_rails_; r++) {
    if (workers_[r].joinable()) workers_[r].join();
  }
  barrier();
  for (int r = 0; r < num_rails_; r++) close_rail(rails_[r]);
  if (zc_fd_ >= 0) {
    if (region_mr_id_) ioctl(zc_fd_, MGBE_ZC_IOC_DEREG_MR, &region_mr_id_);
    close(zc_fd_);
  }
  free_region(region_);
  cudaFree(d_seq_);
  cudaFree(d_counters_);
  if (sock_peer_ >= 0) close(sock_peer_);
  if (sock_listen_ >= 0) close(sock_listen_);
}

void MgbeTp2Backend::barrier() {
  char t = 0;
  for (int lap = 0; lap < 2; lap++) {
    if (rank_ == 0) {
      send_all(sock_peer_, &t, 1);
      recv_all(sock_peer_, &t, 1);
    } else {
      recv_all(sock_peer_, &t, 1);
      send_all(sock_peer_, &t, 1);
    }
  }
}

void MgbeTp2Backend::allgather_host(const void* mine, void* all, size_t n) {
  if (n > 65536) die("comm(mgbe_zc): allgather_host %zu bytes too large", n);
  char* a = (char*)all;
  memcpy(a + rank_ * n, mine, n);
  if (rank_ == 0) {
    send_all(sock_peer_, mine, n);
    recv_all(sock_peer_, a + peer_ * n, n);
  } else {
    recv_all(sock_peer_, a + peer_ * n, n);
    send_all(sock_peer_, mine, n);
  }
}

ProxyStats MgbeTp2Backend::stats() const {
  ProxyStats ps{};
  ps.posted = total_posted_;
  for (int r = 0; r < num_rails_; r++) {
    ps.post_calls += rails_[r].stat_posts;
    ps.post_retries += rails_[r].stat_retries;
  }
  return ps;
}

std::string MgbeTp2Backend::describe() const {
  char b[3072];
  int o = snprintf(b, sizeof b, "rank %d/2 mgbe_zc: next_post %lu posted %lu rails %d\n",
                   rank_, (unsigned long)next_post_, (unsigned long)total_posted_, num_rails_);
  for (int r = 0; r < num_rails_ && o < (int)sizeof b; r++) {
    const RailChan& ch = rails_[r];
    o += snprintf(b + o, sizeof b - o,
                  "  rail %d (mgbe%u_0): q=%lu/%lu in_prog=%d(rem=%u,cts=%u,q=%d) rx_exp=%lu "
                  "bulk=%d(st=%u,got=%u/%u,base=%u/%u,cts=%u,hw=%u) dq=(tx=%u/%u,rx=%u/%u) "
                  "eager=%lu ddp=%lu retrans=%lu nack=%lu flush=%lu ctxt=%lu\n",
                  r, ch.port, (unsigned long)ch.q_cons.load(std::memory_order_relaxed),
                  (unsigned long)ch.q_prod.load(std::memory_order_relaxed), (int)ch.tx_in_progress,
                  ch.tx_win_rem, (unsigned)ch.tx_last_cts_gen, (int)ch.tx_quiesce_pending,
                  (unsigned long)ch.rx_expected_msg_seq, (int)ch.rx_bulk_active, (unsigned)ch.rx_state,
                  ch.rx_got, ch.rx_win_cnt, ch.rx_base_pkt, ch.rx_total_pkts, (unsigned)ch.rx_cts_gen,
                  hw_rx_posted(ch), ch.data_q.tx_cons, ch.data_q.tx_prod, ch.data_q.rx_cons, ch.data_q.rx_prod,
                  (unsigned long)ch.stat_eager, (unsigned long)ch.stat_ddp, (unsigned long)ch.stat_retrans,
                  (unsigned long)ch.stat_nacks, (unsigned long)ch.stat_flushes, (unsigned long)ch.stat_ctxt);
  }
  static const char* names[] = {"f0", "f1", "f2", "f3", "f4", "f5", "post"};
  for (int p = 0; p < kSlots && o < (int)sizeof b; p++) {
    o += snprintf(b + o, sizeof b - o, "  slot %d:", p);
    for (int k = 0; k <= kPost && o < (int)sizeof b; k++) {
      const Flag* fp = (const Flag*)(base_ + L_.flag(p, k));
      o += snprintf(b + o, sizeof b - o, " %s=%lu", names[k], (unsigned long)fp->seq);
    }
    o += snprintf(b + o, sizeof b - o, "\n");
  }
  return b;
}

// ---------------------------------------------------------------- Dispatch & per-rail transport

void MgbeTp2Backend::dispatch_collective(uint64_t seq, uint32_t n, uint32_t op) {
  const int p = (int)(seq % kSlots);
  uint32_t seg_off = 0, seg_len = n;
  if (op == kOpReduceScatter) {
    seg_len = n / 2;
    seg_off = (uint32_t)peer_ * seg_len;
  }

  auto push = [&](int r, uint32_t off, uint32_t len, uint8_t fmask) {
    RailChan& ch = rails_[r];
    const uint64_t prod = ch.q_prod.load(std::memory_order_relaxed);
    while ((prod - ch.q_cons.load(std::memory_order_acquire)) >= RailChan::kQSize) {
      if (r == 0) step_rail(ch);
    }
    RailDispatch& d = ch.q[prod & RailChan::kQMask];
    d.coll_seq = seq;
    d.src_off = L_.send[p] + off;
    d.dst_off = L_.peer[p] + off;
    d.nbytes = n;
    d.len = len;
    d.op_kind = (uint8_t)op;
    d.slot_idx = (uint8_t)p;
    d.flag_mask = fmask;
    ch.q_prod.store(prod + 1, std::memory_order_release);
  };

  // Single-rail fast path for tiny payloads (<= 256 B) or single-rail config
  const uint32_t base_chunk = (num_rails_ > 1) ? ((seg_len / (uint32_t)num_rails_) & ~63U) : 0U;
  if (num_rails_ == 1 || seg_len <= kStripeMinBytes || base_chunk == 0) {
    push(0, seg_off, seg_len, 0x3FU);
  } else {
    for (int r = 0; r < num_rails_; r++) {
      const uint32_t r_off = seg_off + (uint32_t)r * base_chunk;
      const uint32_t r_len = (r + 1 == num_rails_) ? (seg_len - (uint32_t)r * base_chunk) : base_chunk;
      const uint8_t fmask = (r + 1 < num_rails_)
                                ? (uint8_t)(1U << r)
                                : (uint8_t)(0x3FU & ~((1U << r) - 1U));
      push(r, r_off, r_len, fmask);
    }
  }
  total_posted_++;
}

void MgbeTp2Backend::post_bulk_rx_window(RailChan& ch, uint64_t now) {
  if (ch.rx_base_pkt >= ch.rx_total_pkts) {
    complete_rx_msg(ch, ch.rx_expected_msg_seq, ch.rx_rts.coll_seq, ch.rx_rts.nbytes,
                    ch.rx_rts.op_kind, ch.rx_rts.slot_idx, ch.rx_rts.flag_mask);
    return;
  }
  const uint32_t max_win = ch.rx_bulk_use_bounce ? kBulkBounceWinPkts : kBulkWinMaxPkts;
  ch.rx_state = kRxNormal;
  ch.rx_win_cnt = std::min(ch.rx_total_pkts - ch.rx_base_pkt, max_win);
  ch.rx_got = 0;
  ch.rx_good = 0;
  ch.rx_gap = false;
  ch.rx_cts_retries = 0;
  ch.rx_cts_gen++;
  if (ch.rx_cts_gen == 0) ch.rx_cts_gen = 1;
  ch.rx_last_ns = now;

  const uint64_t dst_iova = ch.rx_bulk_use_bounce
                                ? (ch.bounce_iova + kUnalignRxOff)
                                : (ch.region_iova + ch.rx_rts.dst_off + (uint64_t)ch.rx_base_pkt * kMaxPayload);
  data_post_rx_ddp(ch, dst_iova, ch.rx_win_cnt);

  Tp2WireHdr cts{};
  cts.opcode = kWireCts;
  cts.msg_seq = ch.rx_expected_msg_seq;
  cts.psn = ch.rx_base_pkt;
  cts.win_pkts = (uint16_t)ch.rx_win_cnt;
  cts.cts_gen = ch.rx_cts_gen;
  send_ctrl_hdr(ch, cts);
}

void MgbeTp2Backend::start_rx_quiesce(RailChan& ch, uint64_t now) {
  ch.rx_state = kRxWaitQuiesce;
  ch.rx_quiesce_gen++;
  if (ch.rx_quiesce_gen == 0) ch.rx_quiesce_gen = 1;
  ch.rx_flush_ns = now;
  ch.stat_nacks++;

  Tp2WireHdr nack{};
  nack.opcode = kWireNack;
  nack.msg_seq = ch.rx_expected_msg_seq;
  nack.cts_gen = ch.rx_cts_gen;
  nack.psn = ch.rx_quiesce_gen;
  nack.win_pkts = 0;
  send_ctrl_hdr(ch, nack);
}

void MgbeTp2Backend::complete_rx_msg(RailChan& ch, uint64_t msg_seq, uint64_t coll_seq, uint32_t nbytes,
                                     uint8_t op_kind, uint8_t slot_idx, uint8_t flag_mask) {
  for (int k = 0; k < kNumWait; k++) {
    if (flag_mask & (1U << k)) {
      Flag* fl = flag(slot_idx, k);
      fl->nbytes = nbytes;
      fl->op = op_kind;
    }
  }
  asm volatile("dsb sy" ::: "memory");
  for (int k = 0; k < kNumWait; k++) {
    if (flag_mask & (1U << k)) {
      __atomic_store_n(&flag(slot_idx, k)->seq, coll_seq, __ATOMIC_RELEASE);
    }
  }
  ch.rx_expected_msg_seq = msg_seq + 1;
  ch.rx_bulk_active = false;

  Tp2WireHdr ack{};
  ack.opcode = kWireAck;
  ack.msg_seq = msg_seq;
  send_ctrl_hdr(ch, ack);
}

bool MgbeTp2Backend::step_rail(RailChan& ch) {
  bool worked = false;
  const uint64_t now = now_ns();

  // 1. Poll VDMA ctrl_chan (control + 0.5-RTT Eager RX)
  const Tp2WireHdr* hdr = nullptr;
  const uint8_t* payload = nullptr;
  bool valid = false;
  int ctrl_budget = 64;
  while (ctrl_budget-- > 0 && ctrl_peek(ch, &hdr, &payload, &valid)) {
    worked = true;
    const uint32_t clen = valid ? (kHdrBytes + hdr->payload_len) : kHdrBytes;
    if (valid) {
      const uint8_t op = hdr->opcode;
      if (op == kWireEager) {
        if (hdr->msg_seq < ch.rx_expected_msg_seq) {
          Tp2WireHdr ack{};
          ack.opcode = kWireAck;
          ack.msg_seq = hdr->msg_seq;
          send_ctrl_hdr(ch, ack);
        } else if (hdr->msg_seq == ch.rx_expected_msg_seq) {
          if (hdr->payload_len > 0) {
            uint8_t* dst = base_ + hdr->dst_off;
            memcpy(dst, payload, hdr->payload_len);
            // Clean & invalidate to PoC: GPU __ldcv sees fresh data AND no dirty CPU cache lines
            // linger in HostRegion to collide with future non-snooping DDP DMA on the same slot!
            cache_inval_range(dst, hdr->payload_len);
          }
          complete_rx_msg(ch, hdr->msg_seq, hdr->coll_seq, hdr->nbytes, hdr->op_kind,
                          hdr->slot_idx, hdr->flag_mask);
        }
      } else if (op == kWireRts) {
        if (hdr->msg_seq < ch.rx_expected_msg_seq) {
          Tp2WireHdr ack{};
          ack.opcode = kWireAck;
          ack.msg_seq = hdr->msg_seq;
          send_ctrl_hdr(ch, ack);
        } else if (hdr->msg_seq == ch.rx_expected_msg_seq && !ch.rx_bulk_active) {
          ch.rx_bulk_active = true;
          ch.rx_rts = *hdr;
          ch.rx_bulk_use_bounce = (hdr->dst_off & 63ULL) != 0;
          ch.rx_total_pkts = (hdr->slice_len + kMaxPayload - 1U) / kMaxPayload;
          ch.rx_base_pkt = 0;
          ch.rx_cts_gen = 0;
          ch.rx_quiesce_gen = 0;
          ch.rx_pad_gen = 0;
          ch.rx_state = kRxNormal;
          post_bulk_rx_window(ch, now);
        } else if (hdr->msg_seq == ch.rx_expected_msg_seq && ch.rx_bulk_active &&
                   ch.rx_state == kRxNormal && ch.rx_got == 0 && ch.rx_base_pkt == 0 &&
                   (now - ch.rx_last_ns) > 150000ULL) {
          // Initial CTS was lost and sender retried RTS: immediately re-send CTS.
          Tp2WireHdr cts{};
          cts.opcode = kWireCts;
          cts.msg_seq = ch.rx_expected_msg_seq;
          cts.psn = ch.rx_base_pkt;
          cts.win_pkts = (uint16_t)ch.rx_win_cnt;
          cts.cts_gen = ch.rx_cts_gen;
          send_ctrl_hdr(ch, cts);
          ch.rx_last_ns = now;
        }
      } else if (op == kWireAckQuery) {
        if (hdr->msg_seq < ch.rx_expected_msg_seq) {
          Tp2WireHdr ack{};
          ack.opcode = kWireAck;
          ack.msg_seq = hdr->msg_seq;
          send_ctrl_hdr(ch, ack);
        }
      } else if (op == kWireAck) {
        if (ch.tx_in_progress && hdr->msg_seq == ch.cur_tx_msg_seq) {
          ch.slot_acked[ch.cur_job.slot_idx].store(ch.cur_job.coll_seq, std::memory_order_release);
          ch.tx_in_progress = false;
          ch.tx_win_rem = 0;
          ch.tx_quiesce_pending = false;
          const uint64_t c = ch.q_cons.load(std::memory_order_relaxed);
          ch.q_cons.store(c + 1, std::memory_order_release);
        }
      } else if (op == kWireCts) {
        if (ch.tx_in_progress && !ch.tx_is_eager) {
          if (hdr->msg_seq == ch.cur_tx_msg_seq && hdr->win_pkts > 0) {
            reclaim_tx(ch.data_q);
            const bool new_gen = (hdr->cts_gen != ch.tx_last_cts_gen);
            const bool same_gen_retry =
                (!new_gen) && (ch.tx_win_rem == 0) && !ch.tx_quiesce_pending &&
                (ch.data_q.tx_cons == ch.data_q.tx_prod) && ((now - ch.tx_done_send_ns) > 3500000ULL);
            if (new_gen || same_gen_retry) {
              if (!new_gen) ch.stat_retrans++;
              ch.tx_quiesce_pending = false;
              ch.tx_win_start = hdr->psn;
              ch.tx_win_rem = hdr->win_pkts;
              ch.tx_win_idx = 0;
              ch.tx_last_cts_gen = hdr->cts_gen;
              ch.tx_sent_all = false;
              ch.tx_last_send_ns = now;
            }
          } else if (hdr->msg_seq == ch.cur_tx_msg_seq + 1 && hdr->win_pkts > 0) {
            ch.stashed_cts = *hdr;
            ch.has_stashed_cts = true;
          }
        } else if (hdr->msg_seq == ch.next_tx_msg_seq && hdr->win_pkts > 0) {
          ch.stashed_cts = *hdr;
          ch.has_stashed_cts = true;
        }
      } else if (op == kWireNack) {
        if (ch.tx_in_progress && !ch.tx_is_eager && hdr->msg_seq == ch.cur_tx_msg_seq) {
          // Stop transmitting remaining packets of the current window and reply with kWireFlushAck
          // once data_q TX ring is 100% drained onto the wire.
          ch.tx_win_rem = 0;
          ch.tx_sent_all = false;
          ch.tx_quiesce_pending = true;
          ch.tx_quiesce_cts_gen = hdr->cts_gen;
          ch.tx_quiesce_gen = hdr->psn;
          ch.tx_last_send_ns = now;
          ch.stat_retrans++;
        }
      } else if (op == kWireFlushAck) {
        if (ch.rx_bulk_active && ch.rx_state == kRxWaitQuiesce &&
            hdr->msg_seq == ch.rx_expected_msg_seq &&
            hdr->cts_gen == ch.rx_cts_gen &&
            hdr->psn == ch.rx_quiesce_gen) {
          ch.rx_state = kRxDrainFifo;
          ch.rx_drain_quiet_ns = now;
          ch.rx_fifo_probed = false;
        }
      } else if (op == kWireFlushPadReq) {
        if (ch.tx_in_progress && !ch.tx_is_eager && hdr->msg_seq == ch.cur_tx_msg_seq &&
            hdr->win_pkts > 0 &&
            (hdr->cts_gen != ch.tx_last_pad_cts_gen || hdr->psn != ch.tx_last_pad_gen)) {
          ch.tx_win_rem = 0;
          ch.tx_sent_all = false;
          ch.tx_quiesce_pending = false;
          ch.tx_last_pad_cts_gen = hdr->cts_gen;
          ch.tx_last_pad_gen = hdr->psn;
          const uint32_t pad_cnt = hdr->win_pkts;
          Tp2WireHdr pad{};
          pad.opcode = kWireFlushPad;
          pad.msg_seq = ch.cur_tx_msg_seq;
          pad.cts_gen = hdr->cts_gen;
          pad.psn = hdr->psn;
          for (uint32_t p = 0; p < pad_cnt; p++) {
            if (!fault_should_drop(ch, fault_every_)) {
              send_gather_pkt(ch, ch.data_q, MGBE_ZC_ETHTYPE_DATA, pad, ch.bounce_iova, kFlushPadBytes,
                              (p + 1U == pad_cnt) || ((p & 31U) == 31U));
            }
          }
          if (__builtin_expect(fault_every_ != 0, 0) && ch.data_q.tx_prod != ch.data_q.tx_cons) {
            const uint32_t tail = ch.data_q.tx_prod & kRingMask;
            mmio_w32(ch.data_q.ch_reg, MGBE_CH_TDTLP,
                     (uint32_t)(ch.data_q.tx_ring_iova + (uint64_t)tail * 16ULL));
          }
          ch.tx_last_send_ns = now;
          ch.stat_flushes += pad_cnt;
        }
      }
    }
    ctrl_consume(ch, clen);
  }

  // 2. Drive Bulk Zero-Copy DDP RX on VDMA data_chan
  if (ch.rx_bulk_active) {
    DataComp comps[64];
    if (ch.rx_state == kRxWaitQuiesce) {
      const int n = data_poll_rx(ch, comps, 64);
      if (n > 0) worked = true;
      if (now - ch.rx_flush_ns > 500000ULL) {
        Tp2WireHdr nack{};
        nack.opcode = kWireNack;
        nack.msg_seq = ch.rx_expected_msg_seq;
        nack.cts_gen = ch.rx_cts_gen;
        nack.psn = ch.rx_quiesce_gen;
        nack.win_pkts = 0;
        send_ctrl_hdr(ch, nack);
        ch.rx_flush_ns = now;
        worked = true;
      }
    } else if (ch.rx_state == kRxDrainFifo) {
      const int n = data_poll_rx(ch, comps, 64);
      if (n > 0) {
        worked = true;
        ch.rx_drain_quiet_ns = now;
      }
      uint32_t hw_rem = hw_rx_posted(ch);
      if (hw_rem == 0) {
        // Post scratch descriptors into bounce so any packets buffered in Tegra MGBE MTL RX FIFO
        // drain immediately and never spill into the next DDP window.
        data_post_rx_ddp(ch, ch.bounce_iova + kDrainRxOff, kDrainBurstPkts);
        ch.rx_drain_quiet_ns = now;
        ch.rx_fifo_probed = true;
        worked = true;
      } else if ((now - ch.rx_drain_quiet_ns) >= 50000ULL) {
        // TX is quiescent, wire + hardware MTL RX FIFO have been silent for 50 us with free RX
        // descriptors posted. Request exactly hw_rem FlushPad frames to re-align rx_cons == rx_prod.
        ch.rx_state = kRxPadFlush;
        ch.rx_pad_gen++;
        if (ch.rx_pad_gen == 0) ch.rx_pad_gen = 1;
        ch.rx_flush_ns = now;
        Tp2WireHdr preq{};
        preq.opcode = kWireFlushPadReq;
        preq.msg_seq = ch.rx_expected_msg_seq;
        preq.cts_gen = ch.rx_cts_gen;
        preq.psn = ch.rx_pad_gen;
        preq.win_pkts = (uint16_t)hw_rem;
        send_ctrl_hdr(ch, preq);
        worked = true;
      }
    } else if (ch.rx_state == kRxPadFlush) {
      const int n = data_poll_rx(ch, comps, 64);
      if (n > 0) {
        worked = true;
        ch.rx_flush_ns = now;
      }
      const uint32_t hw_rem = hw_rx_posted(ch);
      if (hw_rem == 0) {
        post_bulk_rx_window(ch, now);
        worked = true;
      } else if ((now - ch.rx_flush_ns) > 1500000ULL) {
        ch.rx_pad_gen++;
        if (ch.rx_pad_gen == 0) ch.rx_pad_gen = 1;
        ch.rx_flush_ns = now;
        Tp2WireHdr preq{};
        preq.opcode = kWireFlushPadReq;
        preq.msg_seq = ch.rx_expected_msg_seq;
        preq.cts_gen = ch.rx_cts_gen;
        preq.psn = ch.rx_pad_gen;
        preq.win_pkts = (uint16_t)hw_rem;
        send_ctrl_hdr(ch, preq);
        worked = true;
      }
    } else {
      // kRxNormal
      bool saw_last = false;
      const int n = data_poll_rx(ch, comps, 64);
      if (n > 0) {
        worked = true;
        ch.rx_last_ns = now;
        for (int i = 0; i < n; i++) {
          if (!comps[i].err &&
              comps[i].hdr->msg_seq == ch.rx_expected_msg_seq &&
              comps[i].hdr->opcode == kWireBulkData &&
              comps[i].hdr->cts_gen == ch.rx_cts_gen) {
            if (!ch.rx_gap && comps[i].hdr->psn == ch.rx_good) ch.rx_good++;
            else ch.rx_gap = true;
            if (comps[i].hdr->psn + 1U == ch.rx_win_cnt && ch.rx_gap) saw_last = true;
          } else {
            ch.rx_gap = true;
          }
          ch.rx_got++;
        }
      }
      const uint32_t hw_rem = hw_rx_posted(ch);
      if (ch.rx_got == 0 && hw_rem > 0) {
        if (now - ch.rx_last_ns > 2000000ULL) {
          if (ch.rx_cts_retries < 2U) {
            Tp2WireHdr cts{};
            cts.opcode = kWireCts;
            cts.msg_seq = ch.rx_expected_msg_seq;
            cts.psn = ch.rx_base_pkt;
            cts.win_pkts = (uint16_t)ch.rx_win_cnt;
            cts.cts_gen = ch.rx_cts_gen;
            send_ctrl_hdr(ch, cts);
            ch.rx_cts_retries++;
            ch.rx_last_ns = now;
          } else {
            start_rx_quiesce(ch, now);
          }
          worked = true;
        }
      } else {
        const bool timed_out = (hw_rem > 0) && (now - ch.rx_last_ns > 2000000ULL);
        if (hw_rem == 0 || ch.rx_got == ch.rx_win_cnt || saw_last || timed_out) {
          if (!ch.rx_gap && ch.rx_good == ch.rx_win_cnt && hw_rem == 0) {
            if (ch.rx_bulk_use_bounce) {
              const size_t byte_off = (size_t)ch.rx_base_pkt * kMaxPayload;
              const size_t copy_bytes = std::min<size_t>((size_t)ch.rx_win_cnt * kMaxPayload,
                                                         ch.rx_rts.slice_len - byte_off);
              cache_inval_range(ch.bounce_va + kUnalignRxOff, copy_bytes);
              uint8_t* dst = base_ + ch.rx_rts.dst_off + byte_off;
              memcpy(dst, ch.bounce_va + kUnalignRxOff, copy_bytes);
              cache_inval_range(dst, copy_bytes);
            }
            ch.rx_base_pkt += ch.rx_win_cnt;
            if (ch.rx_base_pkt >= ch.rx_total_pkts) {
              complete_rx_msg(ch, ch.rx_expected_msg_seq, ch.rx_rts.coll_seq, ch.rx_rts.nbytes,
                              ch.rx_rts.op_kind, ch.rx_rts.slot_idx, ch.rx_rts.flag_mask);
            } else {
              post_bulk_rx_window(ch, now);
            }
          } else {
            if (ch.rx_bulk_use_bounce && ch.rx_good > 0) {
              const size_t byte_off = (size_t)ch.rx_base_pkt * kMaxPayload;
              const size_t copy_bytes = std::min<size_t>((size_t)ch.rx_good * kMaxPayload,
                                                         ch.rx_rts.slice_len - byte_off);
              cache_inval_range(ch.bounce_va + kUnalignRxOff, copy_bytes);
              uint8_t* dst = base_ + ch.rx_rts.dst_off + byte_off;
              memcpy(dst, ch.bounce_va + kUnalignRxOff, copy_bytes);
              cache_inval_range(dst, copy_bytes);
            }
            ch.rx_base_pkt += ch.rx_good;
            start_rx_quiesce(ch, now);
          }
          worked = true;
        }
      }
    }
  }

  // 3. Start next queued TX job if idle
  if (!ch.tx_in_progress) {
    const uint64_t cons = ch.q_cons.load(std::memory_order_relaxed);
    if (cons < ch.q_prod.load(std::memory_order_acquire)) {
      worked = true;
      ch.cur_job = ch.q[cons & RailChan::kQMask];
      ch.cur_tx_msg_seq = ch.next_tx_msg_seq++;
      ch.tx_in_progress = true;
      ch.tx_is_eager = (ch.cur_job.len <= kEagerMaxPerRail);
      ch.tx_sent_all = false;
      ch.tx_quiesce_pending = false;
      ch.tx_win_start = 0;
      ch.tx_win_rem = 0;
      ch.tx_win_idx = 0;
      ch.tx_last_cts_gen = 0;
      ch.tx_quiesce_cts_gen = 0;
      ch.tx_quiesce_gen = 0;
      ch.tx_last_pad_cts_gen = 0;
      ch.tx_last_pad_gen = 0;
      ch.tx_done_send_ns = now;

      if (ch.tx_is_eager) {
        ch.stat_eager++;
        Tp2WireHdr eh{};
        eh.opcode = kWireEager;
        eh.flag_mask = ch.cur_job.flag_mask;
        eh.slot_idx = ch.cur_job.slot_idx;
        eh.op_kind = ch.cur_job.op_kind;
        eh.msg_seq = ch.cur_tx_msg_seq;
        eh.coll_seq = ch.cur_job.coll_seq;
        eh.nbytes = ch.cur_job.nbytes;
        eh.dst_off = ch.cur_job.dst_off;
        eh.slice_len = ch.cur_job.len;
        eh.win_pkts = 1;
        send_gather_pkt(ch, ch.ctrl_q, MGBE_ZC_ETHTYPE_CTRL, eh,
                        ch.region_iova + ch.cur_job.src_off, (uint16_t)ch.cur_job.len, true);
        ch.tx_last_send_ns = now;
      } else {
        ch.stat_ddp++;
        ch.tx_total_pkts = (ch.cur_job.len + kMaxPayload - 1U) / kMaxPayload;
        Tp2WireHdr rts{};
        rts.opcode = kWireRts;
        rts.flag_mask = ch.cur_job.flag_mask;
        rts.slot_idx = ch.cur_job.slot_idx;
        rts.op_kind = ch.cur_job.op_kind;
        rts.msg_seq = ch.cur_tx_msg_seq;
        rts.coll_seq = ch.cur_job.coll_seq;
        rts.nbytes = ch.cur_job.nbytes;
        rts.dst_off = ch.cur_job.dst_off;
        rts.slice_len = ch.cur_job.len;
        send_ctrl_hdr(ch, rts);
        ch.tx_last_send_ns = now;

        if (ch.has_stashed_cts && ch.stashed_cts.msg_seq == ch.cur_tx_msg_seq) {
          ch.tx_win_start = ch.stashed_cts.psn;
          ch.tx_win_rem = ch.stashed_cts.win_pkts;
          ch.tx_win_idx = 0;
          ch.tx_last_cts_gen = ch.stashed_cts.cts_gen;
        }
        ch.has_stashed_cts = false;
      }
    }
  }

  // 4. Drive active TX job (bursts + loss recovery timers)
  if (ch.tx_in_progress) {
    if (ch.tx_is_eager) {
      if (now - ch.tx_last_send_ns > 250000ULL) {
        Tp2WireHdr eh{};
        eh.opcode = kWireEager;
        eh.flag_mask = ch.cur_job.flag_mask;
        eh.slot_idx = ch.cur_job.slot_idx;
        eh.op_kind = ch.cur_job.op_kind;
        eh.msg_seq = ch.cur_tx_msg_seq;
        eh.coll_seq = ch.cur_job.coll_seq;
        eh.nbytes = ch.cur_job.nbytes;
        eh.dst_off = ch.cur_job.dst_off;
        eh.slice_len = ch.cur_job.len;
        eh.win_pkts = 1;
        send_gather_pkt(ch, ch.ctrl_q, MGBE_ZC_ETHTYPE_CTRL, eh,
                        ch.region_iova + ch.cur_job.src_off, (uint16_t)ch.cur_job.len, true);
        ch.tx_last_send_ns = now;
        ch.stat_retrans++;
        worked = true;
      }
    } else {
      if (ch.tx_quiesce_pending) {
        reclaim_tx(ch.data_q);
        if (ch.data_q.tx_cons == ch.data_q.tx_prod) {
          Tp2WireHdr fack{};
          fack.opcode = kWireFlushAck;
          fack.msg_seq = ch.cur_tx_msg_seq;
          fack.cts_gen = ch.tx_quiesce_cts_gen;
          fack.psn = ch.tx_quiesce_gen;
          send_ctrl_hdr(ch, fack);
          ch.tx_quiesce_pending = false;
          ch.tx_done_send_ns = now;
          ch.tx_last_send_ns = now;
          worked = true;
        }
      } else if (ch.tx_win_rem > 0) {
        worked = true;
        const uint32_t batch = std::min(ch.tx_win_rem, kTxBatchPkts);
        Tp2WireHdr dh{};
        dh.opcode = kWireBulkData;
        dh.msg_seq = ch.cur_tx_msg_seq;
        dh.cts_gen = ch.tx_last_cts_gen;
        bool need_db = false;
        for (uint32_t b = 0; b < batch; b++) {
          const uint32_t abs_pkt = ch.tx_win_start + ch.tx_win_idx;
          if (abs_pkt >= ch.tx_total_pkts) {
            ch.tx_win_rem = 0;
            break;
          }
          const uint64_t off = (uint64_t)abs_pkt * kMaxPayload;
          const uint16_t plen = (uint16_t)std::min<uint64_t>(kMaxPayload, ch.cur_job.len - off);
          dh.psn = ch.tx_win_idx;
          const bool drop_this = fault_should_drop(ch, fault_every_);
          if (!drop_this) {
            const bool ring_now = (b + 1U == batch);
            send_gather_pkt(ch, ch.data_q, MGBE_ZC_ETHTYPE_DATA, dh,
                            ch.region_iova + ch.cur_job.src_off + off, plen, ring_now);
            need_db = !ring_now;
          }
          ch.tx_win_idx++;
          ch.tx_win_rem--;
          if (abs_pkt + 1U == ch.tx_total_pkts) ch.tx_sent_all = true;
        }
        if (need_db) {
          const uint32_t tail = ch.data_q.tx_prod & kRingMask;
          mmio_w32(ch.data_q.ch_reg, MGBE_CH_TDTLP,
                   (uint32_t)(ch.data_q.tx_ring_iova + (uint64_t)tail * 16ULL));
          ch.stat_posts++;
        }
        if (ch.tx_win_rem == 0) {
          ch.tx_done_send_ns = now;
          ch.tx_last_send_ns = now;
        }
      } else if (ch.tx_sent_all) {
        if (now - ch.tx_last_send_ns > 300000ULL) {
          Tp2WireHdr q{};
          q.opcode = kWireAckQuery;
          q.msg_seq = ch.cur_tx_msg_seq;
          send_ctrl_hdr(ch, q);
          ch.tx_last_send_ns = now;
          worked = true;
        }
      } else if (ch.tx_last_cts_gen == 0 && (now - ch.tx_last_send_ns > 300000ULL)) {
        Tp2WireHdr rts{};
        rts.opcode = kWireRts;
        rts.flag_mask = ch.cur_job.flag_mask;
        rts.slot_idx = ch.cur_job.slot_idx;
        rts.op_kind = ch.cur_job.op_kind;
        rts.msg_seq = ch.cur_tx_msg_seq;
        rts.coll_seq = ch.cur_job.coll_seq;
        rts.nbytes = ch.cur_job.nbytes;
        rts.dst_off = ch.cur_job.dst_off;
        rts.slice_len = ch.cur_job.len;
        send_ctrl_hdr(ch, rts);
        ch.tx_last_send_ns = now;
        ch.stat_retrans++;
        worked = true;
      }
    }
  }

  reclaim_tx(ch.ctrl_q);
  reclaim_tx(ch.data_q);
  return worked;
}

void MgbeTp2Backend::worker_loop(int rail_idx) {
  RailChan& ch = rails_[rail_idx];
  const uint64_t backoff_ns = (uint64_t)opt_.idle_backoff_ms * 1000000ull;
  uint64_t last_work = now_ns();
  unsigned rounds = 0;
  bool worked = false;

  while (!stop_.load(std::memory_order_relaxed)) {
    if (rail_idx == 0) {
      Flag* f = flag((int)(next_post_ % kSlots), kPost);
      if (load_acquire(&f->seq) == next_post_) {
        io_fence();
        if (next_post_ < tr_.size()) tr_[next_post_].post = now_ns();
        dispatch_collective(next_post_, load_relaxed(&f->nbytes), load_relaxed(&f->op));
        next_post_++;
        worked = true;
      }
      if (next_arrival_ < tr_.size()) {
        const int p = (int)(next_arrival_ % kSlots);
        int got = 0;
        for (int k = 0; k < kNumWait; k++) {
          uint64_t& t = tr_[next_arrival_].arrive[k];
          if (!t && load_acquire(&flag(p, k)->seq) == next_arrival_) t = now_ns();
          got += t != 0;
        }
        if (got == kNumWait) next_arrival_++;
      }
    }

    if (step_rail(ch)) worked = true;
    if (ch.tx_in_progress || ch.rx_bulk_active) worked = true;

    if (backoff_ns && ++rounds == 1024) {
      rounds = 0;
      const uint64_t t = now_ns();
      if (worked) {
        last_work = t;
        worked = false;
      } else if (t - last_work > backoff_ns) {
        usleep(opt_.idle_poll_us);
        rounds = 1023;
      }
    }
  }

  // Brief drain so final outgoing ACKs flush cleanly before closing hardware rings
  const uint64_t drain_until = now_ns() + 50000000ull;
  while (now_ns() < drain_until) {
    step_rail(ch);
    if (!ch.tx_in_progress && ch.q_cons.load(std::memory_order_relaxed) == ch.q_prod.load(std::memory_order_acquire) &&
        ch.ctrl_q.tx_cons == ch.ctrl_q.tx_prod && ch.data_q.tx_cons == ch.data_q.tx_prod)
      break;
    usleep(50);
  }
}

}  // namespace

std::unique_ptr<Ring::Backend> make_mgbe_ring(const Options& o) {
  return std::make_unique<MgbeTp2Backend>(o);
}

}  // namespace comm
