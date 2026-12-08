// Host-sim stub for xaxidma.h. driver.cpp (which uses these) is NOT compiled
// in the host build — the software backend in sim_backend.cpp replaces it.
// driver.h only #includes this header; it doesn't reference these symbols.
#pragma once
#include <stdint.h>
#define XST_SUCCESS 0
#define XAXIDMA_DMA_TO_DEVICE 0
#define XAXIDMA_DEVICE_TO_DMA 1
typedef struct { int unused; } XAxiDma;
typedef struct { int unused; } XAxiDma_Config;
