#pragma once

// Minimal Vitis API compatibility surface used by encoder_app's existing
// driver.  The implementation owns /dev/cereals and translates the same
// simple-mode AXI-DMA operations to Linux MMIO over the kernel-owned coherent
// buffer; the encoder and its optimized scheduling code remain unchanged.

#include <cstddef>
#include <cstdint>
#include <ctime>
#include <unistd.h>

using UINTPTR = uintptr_t;

#define XST_SUCCESS 0
#define XST_FAILURE 1
#define XAXIDMA_DMA_TO_DEVICE 0
#define XAXIDMA_DEVICE_TO_DMA 1
#define XPAR_HARDWARE_ACCELERATOR_0_BASEADDR 0u
#define XPAR_AXI_DMA_0_BASEADDR 0u

struct XAxiDma { int unused; };
struct XAxiDma_Config { int unused; };

extern "C" {
uint32_t Xil_In32(uintptr_t address);
void Xil_Out32(uintptr_t address, uint32_t value);
XAxiDma_Config *XAxiDma_LookupConfig(uintptr_t address);
int XAxiDma_CfgInitialize(XAxiDma *instance, XAxiDma_Config *config);
int XAxiDma_HasSg(XAxiDma *instance);
int XAxiDma_SimpleTransfer(XAxiDma *instance, UINTPTR buffer, uint32_t bytes,
                          int direction);
int XAxiDma_Busy(XAxiDma *instance, int direction);
}

inline void Xil_DCacheFlushRange(UINTPTR, uint32_t) {}
inline void Xil_DCacheInvalidateRange(UINTPTR, uint32_t) {}
