// Host-sim stub for xil_io.h. Routes Xil_In32/Xil_Out32 into the software
// backend's register model (sim_backend.cpp). It covers ID/status/latest
// reduction reads and the host-writable scalar-RAM window used by
// BROADCAST.PE; bulk program and DMA traffic still use the driver API.
#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
uint32_t Xil_In32(uintptr_t addr);
void     Xil_Out32(uintptr_t addr, uint32_t value);
#ifdef __cplusplus
}
#endif
