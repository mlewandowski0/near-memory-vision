#ifndef CEREALS_UAPI_H
#define CEREALS_UAPI_H
#include <linux/ioctl.h>
#include <linux/types.h>

struct cereals_info {
    __u64 dma_address;
    __u64 clock0_hz;
    __u64 clock1_hz;
    __u32 buffer_bytes;
    __u32 abi_version;
};
#define CEREALS_GET_INFO _IOR('C', 0, struct cereals_info)

/* (2026-10-22, io-boost) Extended information: the TX buffer (non-cacheable,
 * mmap offset 0) may be larger than 16 KB (module parameter tx_bytes), and an
 * optional cacheable RX buffer (module parameter rx_bytes) is mapped at
 * CEREALS_RXC_MAP. User space invalidates it (DC CIVAC) after each transfer. */
struct cereals_info2 {
    __u64 dma_address;
    __u64 clock0_hz;
    __u64 clock1_hz;
    __u32 buffer_bytes;
    __u32 abi_version;          /* 2 */
    __u64 rx_dma_address;
    __u32 rx_bytes;             /* 0 when not allocated */
    __u32 reserved;
};
#define CEREALS_GET_INFO2 _IOR('C', 1, struct cereals_info2)
#define CEREALS_RXC_MAP 0x40000000UL
#define CEREALS_DMA_MAP 0x10000UL
#define CEREALS_CTRL_MAP 0x20000UL
#define CEREALS_RX_OFFSET 8192UL
#endif
