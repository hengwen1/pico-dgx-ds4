/* SPDX-License-Identifier: GPL-2.0 WITH Linux-syscall-note */
/*
 * /dev/mgbe_zc UAPI -- shared verbatim with
 *   upstream/ds41f/engine/comm/mgbe_zc_uapi.h
 * in deepseek41-1017-tp4-source-0.1.2.
 */
#ifndef MGBE_ZC_UAPI_H
#define MGBE_ZC_UAPI_H

#ifdef __KERNEL__
#include <linux/types.h>
#include <linux/ioctl.h>
#else
#include <linux/types.h>
#include <stdint.h>
#include <sys/ioctl.h>
#endif

#define MGBE_ZC_DEV_NAME          "mgbe_zc"
#define MGBE_ZC_DEV_PATH          "/dev/mgbe_zc"

#define MGBE_ZC_MAX_PORTS         4U
#define MGBE_ZC_QUEUES_PER_PORT   2U   /* qidx 0 -> VDMA 2 (ctrl/eager), qidx 1 -> VDMA 3 (DDP data) */
#define MGBE_ZC_RING_DESC_CNT     4096U
#define MGBE_ZC_RING_BYTES        (MGBE_ZC_RING_DESC_CNT * 16U) /* 64 KiB */
#define MGBE_ZC_REG_MAP_BYTES     4096U

#define MGBE_ZC_ETHTYPE_CTRL      0x88B5U  /* FRP entry 0 -> VDMA 2 (qidx 0) */
#define MGBE_ZC_ETHTYPE_DATA      0x88B6U  /* FRP entry 1 -> VDMA 3 (qidx 1) */

#define MGBE_ZC_MMAP_SLOT_STRIDE  0x100000ULL
#define MGBE_ZC_MMAP_TX_OFF       0x00000ULL
#define MGBE_ZC_MMAP_RX_OFF       0x10000ULL
#define MGBE_ZC_MMAP_REG_OFF      0x20000ULL

#define MGBE_CH_TDTLP             0x24U  /* TX tail pointer doorbell */
#define MGBE_CH_RDTLP             0x2CU  /* RX tail pointer doorbell */

typedef struct mgbe_hw_desc {
	__u32 d0;
	__u32 d1;
	__u32 d2;
	__u32 d3;
} __attribute__((aligned(16))) mgbe_hw_desc;

#define MGBE_DESC_OWN             (1U << 31)
#define MGBE_DESC_CTXT            (1U << 30)
#define MGBE_DESC_FD              (1U << 29)
#define MGBE_DESC_LD              (1U << 28)

#define MGBE_RDES3_ES_MGBE        (1U << 15)
#define MGBE_RDES3_PL_MASK        0x00003FFFU

#define MGBE_TDES2_B1L_MASK       0x00003FFFU
#define MGBE_TDES3_FL_MASK        0x00007FFFU

typedef struct mgbe_zc_port_info {
	__u32 port;
	__u32 present;
	char  ifname[16];
	__u8  mac[6];
	__u8  pad0[2];
	__u32 link_up;
	__u32 mtu;
	__u32 sph_supported;
	__u32 hw_chan[MGBE_ZC_QUEUES_PER_PORT];
	__u32 pdma_chan[MGBE_ZC_QUEUES_PER_PORT];
	__u32 reg_page_off;
	__u32 ring_desc_cnt;
} mgbe_zc_port_info;

typedef struct mgbe_zc_queue_alloc {
	__u32 port;
	__u32 qidx;
	__u64 tx_ring_iova;
	__u64 rx_ring_iova;
	__u64 mmap_tx_off;
	__u64 mmap_rx_off;
	__u64 mmap_reg_off;
	__u32 ch_reg_off;
	__u32 hw_chan;
} mgbe_zc_queue_alloc;

typedef struct mgbe_zc_queue_start {
	__u32 port;
	__u32 qidx;
	__u32 rx_buf_size;
	__u32 sph_enable;
	__u32 sph_split_bytes;
	__u32 init_rx_tail_idx;
	__u32 cur_tx_desc_lo;
	__u32 cur_rx_desc_lo;
} mgbe_zc_queue_start;

typedef struct mgbe_zc_queue_stop {
	__u32 port;
	__u32 qidx;
} mgbe_zc_queue_stop;

#define MGBE_ZC_MR_DMABUF         (1U << 0)

typedef struct mgbe_zc_mr_req {
	__u64 va;
	__u64 len;
	__s32 dmabuf_fd;
	__u32 flags;
	__u32 mr_id;
	__u32 nents[MGBE_ZC_MAX_PORTS];
	__u64 iova[MGBE_ZC_MAX_PORTS];
	__u64 first_seg_len[MGBE_ZC_MAX_PORTS];
} mgbe_zc_mr_req;

#define MGBE_ZC_IOC_MAGIC         'Z'
#define MGBE_ZC_IOC_PORT_INFO     _IOWR(MGBE_ZC_IOC_MAGIC, 1, struct mgbe_zc_port_info)
#define MGBE_ZC_IOC_QUEUE_ALLOC   _IOWR(MGBE_ZC_IOC_MAGIC, 2, struct mgbe_zc_queue_alloc)
#define MGBE_ZC_IOC_QUEUE_START   _IOWR(MGBE_ZC_IOC_MAGIC, 3, struct mgbe_zc_queue_start)
#define MGBE_ZC_IOC_QUEUE_STOP    _IOWR(MGBE_ZC_IOC_MAGIC, 4, struct mgbe_zc_queue_stop)
#define MGBE_ZC_IOC_REG_MR        _IOWR(MGBE_ZC_IOC_MAGIC, 5, struct mgbe_zc_mr_req)
#define MGBE_ZC_IOC_DEREG_MR      _IOWR(MGBE_ZC_IOC_MAGIC, 6, __u32)
#define MGBE_ZC_IOC_PORT_REINIT   _IOWR(MGBE_ZC_IOC_MAGIC, 7, __u32)

#endif /* MGBE_ZC_UAPI_H */
