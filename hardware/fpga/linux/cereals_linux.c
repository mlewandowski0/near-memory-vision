// SPDX-License-Identifier: GPL-2.0
// Small exclusive-access Linux bring-up driver. The kernel owns allocation,
// DMA address translation, MMIO resources and clock references; C++ owns
// direct-mode AXI-DMA commands. Do not unload/reconfigure while a client is open.
#include <linux/clk.h>
#include <linux/delay.h>
#include <linux/dma-mapping.h>
#include <linux/fs.h>
#include <linux/io.h>
#include <linux/iopoll.h>
#include <linux/miscdevice.h>
#include <linux/mm.h>
#include <linux/module.h>
#include <linux/of.h>
#include <linux/platform_device.h>
#include <linux/uaccess.h>
#include "cereals_uapi.h"

#include <linux/moduleparam.h>

// TX buffer size (non-cacheable, mmap offset 0). 16 KB keeps the original
// layout (TX at 0, RX at CEREALS_RX_OFFSET); io-boost images load the module
// with a larger tx_bytes for whole-input DMAs into the accelerator's store.
static unsigned int tx_bytes = 16384;
module_param(tx_bytes, uint, 0444);
MODULE_PARM_DESC(tx_bytes, "non-cacheable DMA buffer bytes (>= 16384, page multiple)");
// Optional cacheable RX buffer for S2MM; 0 = not allocated.
static unsigned int rx_bytes;
module_param(rx_bytes, uint, 0444);
MODULE_PARM_DESC(rx_bytes, "cacheable RX DMA buffer bytes (0 = none, page multiple)");
#define BUFFER_BYTES tx_bytes
// Highest PL clock the loaded image is signed off for. The default matches the
// 187.5 MHz release; `make module-200mhz` builds for the 2026-09-30 image
// (5 ns route, board-validated at 200 MHz). Never use a raised limit with an
// image that was not implemented and validated at that clock.
#ifndef CEREALS_MAX_PL_HZ
#define CEREALS_MAX_PL_HZ 187512000
#endif
struct cereals_device {
    struct device *dev;
    struct miscdevice misc;
    struct clk_bulk_data clocks[2];
    struct resource *regions[2];
    void __iomem *dma;
    void *buffer;
    dma_addr_t dma_address;
    void *rx_buffer;
    dma_addr_t rx_dma_address;
    atomic_t opened;
};

static int cereals_reset_dma(struct cereals_device *c)
{
    u32 value;
    /* Reset either channel resets the entire AXI DMA, including both sides. */
    writel(4, c->dma);
    return readl_poll_timeout(c->dma, value, !(value & 4), 10, 100000);
}

static int cereals_open(struct inode *inode, struct file *file)
{
    struct miscdevice *misc = file->private_data;
    struct cereals_device *c = container_of(misc, struct cereals_device, misc);
    if (atomic_cmpxchg(&c->opened, 0, 1))
        return -EBUSY;
    file->private_data = c;
    return 0;
}

static int cereals_release(struct inode *inode, struct file *file)
{
    struct cereals_device *c = file->private_data;
    if (cereals_reset_dma(c))
        dev_err(c->dev, "DMA reset timed out on close; reload image before reuse\n");
    atomic_set(&c->opened, 0);
    return 0;
}

static long cereals_ioctl(struct file *file, unsigned int cmd, unsigned long arg)
{
    struct cereals_device *c = file->private_data;
    struct cereals_info info = {0};
    if (cmd == CEREALS_GET_INFO2) {
        struct cereals_info2 info2 = {0};
        info2.dma_address = c->dma_address;
        info2.clock0_hz = clk_get_rate(c->clocks[0].clk);
        info2.clock1_hz = clk_get_rate(c->clocks[1].clk);
        info2.buffer_bytes = BUFFER_BYTES;
        info2.abi_version = 2;
        info2.rx_dma_address = c->rx_buffer ? c->rx_dma_address : 0;
        info2.rx_bytes = c->rx_buffer ? rx_bytes : 0;
        return copy_to_user((void __user *)arg, &info2, sizeof(info2)) ? -EFAULT : 0;
    }
    if (cmd != CEREALS_GET_INFO)
        return -ENOTTY;
    info.dma_address = c->dma_address;
    info.clock0_hz = clk_get_rate(c->clocks[0].clk);
    info.clock1_hz = clk_get_rate(c->clocks[1].clk);
    info.buffer_bytes = BUFFER_BYTES;
    info.abi_version = 1;
    return copy_to_user((void __user *)arg, &info, sizeof(info)) ? -EFAULT : 0;
}

static int cereals_mmap(struct file *file, struct vm_area_struct *vma)
{
    struct cereals_device *c = file->private_data;
    unsigned long offset = vma->vm_pgoff << PAGE_SHIFT;
    unsigned long bytes = vma->vm_end - vma->vm_start;
    struct resource *r;
    if (!(vma->vm_flags & VM_SHARED) || (vma->vm_flags & VM_EXEC))
        return -EINVAL;
    vma->vm_flags |= VM_DONTEXPAND | VM_DONTDUMP;
    if (!offset) {
        if (bytes > BUFFER_BYTES)
            return -EINVAL;
        return dma_mmap_coherent(c->dev, vma, c->buffer, c->dma_address, BUFFER_BYTES);
    }
    if (offset == CEREALS_RXC_MAP) {
        // Normal cacheable mapping of the non-coherent RX buffer. The client
        // cleans+invalidates (DC CIVAC) the lines it reads after each S2MM.
        if (!c->rx_buffer || bytes > rx_bytes)
            return -EINVAL;
        return remap_pfn_range(vma, vma->vm_start,
                               page_to_pfn(virt_to_page(c->rx_buffer)),
                               bytes, vma->vm_page_prot);
    }
    if (offset != CEREALS_DMA_MAP && offset != CEREALS_CTRL_MAP)
        return -EINVAL;
    r = c->regions[offset == CEREALS_CTRL_MAP];
    if (bytes > resource_size(r))
        return -EINVAL;
    vma->vm_flags |= VM_IO;
    vma->vm_page_prot = pgprot_noncached(vma->vm_page_prot);
    return remap_pfn_range(vma, vma->vm_start, r->start >> PAGE_SHIFT,
                          bytes, vma->vm_page_prot);
}

static const struct file_operations cereals_fops = {
    .owner = THIS_MODULE,
    .open = cereals_open,
    .release = cereals_release,
    .unlocked_ioctl = cereals_ioctl,
    .mmap = cereals_mmap,
    .llseek = no_llseek,
};

static int cereals_probe(struct platform_device *pdev)
{
    struct cereals_device *c;
    void __iomem *control;
    int ret;
    c = devm_kzalloc(&pdev->dev, sizeof(*c), GFP_KERNEL);
    if (!c) return -ENOMEM;
    c->dev = &pdev->dev;
    c->clocks[0].id = "pl0";
    c->clocks[1].id = "pl1";
    ret = devm_clk_bulk_get(c->dev, 2, c->clocks);
    if (ret) return dev_err_probe(c->dev, ret, "get clocks\n");
    dev_info(c->dev, "requested device clocks currently %lu/%lu Hz\n",
             clk_get_rate(c->clocks[0].clk), clk_get_rate(c->clocks[1].clk));
    if (!clk_get_rate(c->clocks[0].clk) || !clk_get_rate(c->clocks[1].clk) ||
        clk_get_rate(c->clocks[0].clk) > CEREALS_MAX_PL_HZ ||
        clk_get_rate(c->clocks[1].clk) > CEREALS_MAX_PL_HZ)
        return dev_err_probe(c->dev, -ERANGE, "Clock outside signed-off limit\n");
    if (tx_bytes < 16384 || (tx_bytes % PAGE_SIZE))
        return dev_err_probe(c->dev, -EINVAL, "tx_bytes must be a page multiple >= 16384\n");
    ret = clk_bulk_prepare_enable(2, c->clocks);
    if (ret) return dev_err_probe(c->dev, ret, "enable clocks\n");
    // Single-BRAM image: the accelerator, DMA and interconnect run from an MMCM fed by pl_clk0. The overlay's
    // assigned-clock-rates change pl_clk0 just before probe; the MMCM then re-locks (mmcm_autoreset, under 1 ms)
    // while the PL is held in reset and its AXI clock is unstable. No register access until that is over.
    msleep(10);
    c->regions[0] = platform_get_resource(pdev, IORESOURCE_MEM, 0);
    c->regions[1] = platform_get_resource(pdev, IORESOURCE_MEM, 1);
    c->dma = devm_ioremap_resource(c->dev, c->regions[0]);
    if (IS_ERR(c->dma)) { ret = PTR_ERR(c->dma); goto clocks; }
    control = devm_ioremap_resource(c->dev, c->regions[1]);
    if (IS_ERR(control)) { ret = PTR_ERR(control); goto clocks; }
    if (readl(control + 0x14) != 42) { ret = -ENODEV; goto clocks; }
    // The DMA address bus is 32 bits. Linux's direct-DMA zone support rejects
    // a 31-bit mask here, so independently enforce the narrower HWH DDR_LOW
    // aperture on the returned bus address before exposing it to a client.
    ret = dma_set_mask_and_coherent(c->dev, DMA_BIT_MASK(32));
    if (ret) { dev_err(c->dev, "DMA mask rejected: %d\n", ret); goto clocks; }
    c->buffer = dma_alloc_coherent(c->dev, BUFFER_BYTES, &c->dma_address, GFP_KERNEL);
    if (!c->buffer) { ret = -ENOMEM; goto clocks; }
    if (c->dma_address > 0x80000000ULL - BUFFER_BYTES) {
        dev_err(c->dev, "DMA allocation outside DDR_LOW: %pad\n", &c->dma_address);
        ret = -ERANGE;
        goto buffer;
    }
    memset(c->buffer, 0, BUFFER_BYTES);
    if (rx_bytes) {
        if (rx_bytes % PAGE_SIZE) { ret = -EINVAL; goto buffer; }
        c->rx_buffer = dma_alloc_noncoherent(c->dev, rx_bytes, &c->rx_dma_address,
                                             DMA_FROM_DEVICE, GFP_KERNEL);
        if (!c->rx_buffer) { ret = -ENOMEM; goto buffer; }
        if (c->rx_dma_address > 0x80000000ULL - rx_bytes) {
            dev_err(c->dev, "RX allocation outside DDR_LOW: %pad\n", &c->rx_dma_address);
            ret = -ERANGE;
            goto rx;
        }
        // Hand the (possibly dirty, just allocated) lines to the device once.
        dma_sync_single_for_device(c->dev, c->rx_dma_address, rx_bytes, DMA_FROM_DEVICE);
    }
    atomic_set(&c->opened, 0);
    c->misc.minor = MISC_DYNAMIC_MINOR;
    c->misc.name = "cereals";
    c->misc.fops = &cereals_fops;
    c->misc.parent = c->dev;
    c->misc.mode = 0600;
    platform_set_drvdata(pdev, c);
    ret = misc_register(&c->misc);
    if (ret) goto rx;
    dev_info(c->dev, "DMA=%pad bytes=%u RX=%pad bytes=%u clocks=%lu/%lu Hz\n", &c->dma_address,
             BUFFER_BYTES, &c->rx_dma_address, c->rx_buffer ? rx_bytes : 0,
             clk_get_rate(c->clocks[0].clk), clk_get_rate(c->clocks[1].clk));
    return 0;
rx:
    if (c->rx_buffer)
        dma_free_noncoherent(c->dev, rx_bytes, c->rx_buffer, c->rx_dma_address, DMA_FROM_DEVICE);
buffer:
    dma_free_coherent(c->dev, BUFFER_BYTES, c->buffer, c->dma_address);
clocks:
    clk_bulk_disable_unprepare(2, c->clocks);
    return ret;
}

static int cereals_remove(struct platform_device *pdev)
{
    struct cereals_device *c = platform_get_drvdata(pdev);
    // A platform overlay must only be removed after clients exit and rmmod
    // succeeds; module file references prevent normal rmmod with an open client.
    if (atomic_read(&c->opened)) return -EBUSY;
    misc_deregister(&c->misc);
    if (cereals_reset_dma(c)) {
        // Never return a potentially still-bus-mastered allocation to Linux.
        dev_err(c->dev, "DMA reset failed; retaining buffer until reboot\n");
    } else {
        dma_free_coherent(c->dev, BUFFER_BYTES, c->buffer, c->dma_address);
        if (c->rx_buffer)
            dma_free_noncoherent(c->dev, rx_bytes, c->rx_buffer, c->rx_dma_address,
                                 DMA_FROM_DEVICE);
    }
    clk_bulk_disable_unprepare(2, c->clocks);
    return 0;
}

static const struct of_device_id cereals_match[] = {
    { .compatible = "cereals,linux-test" }, {}
};
MODULE_DEVICE_TABLE(of, cereals_match);
static struct platform_driver cereals_driver = {
    .probe = cereals_probe,
    .remove = cereals_remove,
    .driver = { .name = "cereals-linux", .of_match_table = cereals_match,
                .suppress_bind_attrs = true },
};
module_platform_driver(cereals_driver);
MODULE_LICENSE("GPL");
MODULE_DESCRIPTION("Exclusive CEREALS Linux bring-up MMIO and coherent DMA buffers");
