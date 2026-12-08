// lkpyr_ref.cpp — the PyrLK GPU ports' reference: the A53 baseline itself (cpu_lkpyr.hpp, lkpyr_cpu::Lkpyr at
// 144 x 144), which the hardware repository's examples/optical_flow/cpu_test.cpp checks value for value against the
// C reference pyr::reference_lkpyr. Both GPU programs call lkpyr_reference() in their checks (lkpyr_checks.hpp).
//
// Author: Nicholas Fry (cereals-benchmarks commit 1318bf3, jetson/src/lkpyr_ref.cpp); only the include path and this
// header changed. Built with g++ -std=c++17 -fopenmp, which the header needs (the Nano's CUDA 10.2 stops at C++14).
#include "cpu_lkpyr.hpp"

// One field (f1 -> f2, 144 x 144 bytes each) into out48: 48 x 48 PEs, Fu then Fv per PE, uint16
// (12-bit Q.7, bias 2048).
void lkpyr_reference(const uint8_t *f1,const uint8_t *f2,uint16_t *out48) {
    static lkpyr_cpu::Lkpyr cpu(1);
    cpu.field(f1,f2,out48);
}
