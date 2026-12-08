#pragma once
#include "../sw/small_test/src/encoding.h"
#include "cereals_uapi.h"
#include <array>
#include <chrono>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <stdexcept>
#include <string>
#include <sys/file.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

// Array size: CEREALS_PPA patches per side (6 x 6 PEs each). The deployed image is 8 (48 x 48);
// build with -DCEREALS_PPA=10 for a 60 x 60 image. probe_pixels() checks it against the hardware.
#ifndef CEREALS_PPA
#define CEREALS_PPA 8
#endif
namespace cereals_linux {
constexpr unsigned PPA = CEREALS_PPA, SIDE = 6 * PPA, PIXELS = SIDE * SIDE, TILE_BYTES = 6 * SIDE;
static_assert(PPA % 2 == 0 && PPA <= 10, "RTL needs an even PPA; the DMA halves of the buffer fit up to 10");
using Frame = std::array<uint8_t, PIXELS>;
using Clock = std::chrono::steady_clock;
inline void barrier() {
#if defined(__aarch64__)
    asm volatile("dmb sy" ::: "memory");
#else
    __sync_synchronize();
#endif
}
class Device {
    int fd = -1, lock_fd = -1;
    volatile uint32_t *ctrl = nullptr, *dma = nullptr;
    uint8_t* buffer = nullptr;
    void* map(size_t size, off_t offset) {
        void* p = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, offset);
        if (p == MAP_FAILED) throw std::runtime_error("mmap: " + std::string(std::strerror(errno)));
        return p;
    }
    void clean() {
        if (ctrl) munmap(const_cast<uint32_t*>(ctrl), 65536);
        if (dma) munmap(const_cast<uint32_t*>(dma), 65536);
        if (buffer) munmap(buffer, info.buffer_bytes);
        if (fd >= 0) close(fd);
        if (lock_fd >= 0) close(lock_fd);
    }
public:
    cereals_info info{};
    Device() {
        try {
            lock_fd = open("/run/lock/cereals.lock", O_CREAT | O_RDWR | O_CLOEXEC, 0600);
            if (lock_fd < 0 || flock(lock_fd, LOCK_EX | LOCK_NB)) throw std::runtime_error("CEREALS lock busy");
            fd = open("/dev/cereals", O_RDWR | O_CLOEXEC);
            if (fd < 0) throw std::runtime_error("/dev/cereals: " + std::string(std::strerror(errno)));
            if (ioctl(fd, CEREALS_GET_INFO, &info)) throw std::runtime_error("GET_INFO failed");
            if (info.abi_version != 1 || info.buffer_bytes < CEREALS_RX_OFFSET + PIXELS ||
                info.dma_address + info.buffer_bytes > 0x80000000ULL)
                throw std::runtime_error("Unexpected DMA ABI/range");
            ctrl = static_cast<volatile uint32_t*>(map(65536, CEREALS_CTRL_MAP));
            dma = static_cast<volatile uint32_t*>(map(65536, CEREALS_DMA_MAP));
            buffer = static_cast<uint8_t*>(map(info.buffer_bytes, 0));
            if (read(5) != 42) throw std::runtime_error("Wrong FPGA ID");
            dw(0, 4);
            wait([&] { return !(dr(0) & 4); }, "DMA reset");
            dw(0, 1); dw(0x30, 1);
        } catch (...) { clean(); throw; }
    }
    ~Device() { clean(); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    template<class F> void wait(F predicate, const char* name) {
        auto deadline = Clock::now() + std::chrono::seconds(2);
        while (!predicate()) {
            if (Clock::now() > deadline) {
                std::cerr << "STATUS=" << read(1) << " DONE=" << read(6)
                          << " DMA_MM2S=" << dr(4) << " DMA_S2MM=" << dr(0x34) << std::endl;
                throw std::runtime_error(std::string(name) + " timed out");
            }
        }
    }
    uint32_t read(unsigned w) const { barrier(); auto x = ctrl[w]; barrier(); return x; }
    void write(unsigned w, uint32_t v) { barrier(); ctrl[w] = v; barrier(); }
    uint32_t dr(unsigned offset) const { barrier(); auto x = dma[offset / 4]; barrier(); return x; }
    void dw(unsigned offset, uint32_t v) { barrier(); dma[offset / 4] = v; barrier(); }
    void dma_wait(unsigned offset) {
        wait([&] {
            uint32_t s = dr(offset + 4);
            if (s & 0x770) throw std::runtime_error("AXI DMA error status=" + std::to_string(s));
            return (s & 0x1000) != 0; // IOC, not pre-transfer IDLE
        }, "DMA completion");
        dw(offset + 4, 0x1000);
    }
    void send(const Frame& image, size_t bytes = PIXELS) {
        if (bytes != PIXELS && bytes != TILE_BYTES)
            throw std::runtime_error("Frame must be " + std::to_string(PIXELS) + " bytes or one " +
                                     std::to_string(TILE_BYTES) + "-byte tile");
        std::memcpy(buffer, image.data(), image.size());
        barrier(); // coherent kernel allocation; ordering is still required
        dw(4, 0x7000);
        dw(0x18, static_cast<uint32_t>(info.dma_address));
        dw(0x1c, 0);
        dw(0x28, bytes);
        dma_wait(0);
    }
    Frame receive() {
        std::memset(buffer + CEREALS_RX_OFFSET, 0xcd, PIXELS);
        barrier();
        dw(0x34, 0x7000);
        dw(0x48, static_cast<uint32_t>(info.dma_address + CEREALS_RX_OFFSET));
        dw(0x4c, 0);
        dw(0x58, PIXELS);
        write(0, 0x10);
        dma_wait(0x30);
        if (dr(0x58) != PIXELS) throw std::runtime_error("Unexpected DMA receive length");
        Frame result;
        barrier(); std::memcpy(result.data(), buffer + CEREALS_RX_OFFSET, result.size());
        return result;
    }
    // The RTL has no size register. One unload into an oversized S2MM window returns the
    // image's frame length (36 * PPA^2 bytes); TLAST ends the transfer.
    uint32_t probe_pixels() {
        const uint32_t window = info.buffer_bytes - CEREALS_RX_OFFSET;
        dw(0x34, 0x7000);
        dw(0x48, static_cast<uint32_t>(info.dma_address + CEREALS_RX_OFFSET));
        dw(0x4c, 0);
        dw(0x58, window);
        write(0, 0x10);
        dma_wait(0x30);
        return dr(0x58);
    }
    void execute(const std::vector<uint32_t>& words, unsigned start = 0) {
        if (words.empty() || start + words.size() > 8192) throw std::runtime_error("Invalid instruction range");
        if (!(read(1) & 1)) throw std::runtime_error("Not ready before execute");
        const auto before = read(6);
        for (size_t i = 0; i < words.size(); ++i) write(10 + start + i, words[i]);
        if (start + words.size() < 8192) write(10 + start + words.size(), 0);
        write(2, start); write(3, start + words.size()); write(0, 3);
        wait([&] { return read(6) != before; }, "Kernel completion");
        if (read(6) != before + 1 || !(read(1) & 1)) throw std::runtime_error("Unexpected completion");
    }
    void load(int base, const Frame& image) {
        send(image);
        std::vector<uint32_t> p{cereals::enc_setp()};
        for (int b = 0; b < 8; ++b) p.push_back(cereals::enc_ldg(base + b, b));
        execute(p);
    }
    Frame store(int base) {
        std::vector<uint32_t> p{cereals::enc_setp()};
        for (int b = 0; b < 8; ++b) p.push_back(cereals::enc_stg(base + b, b));
        execute(p);
        return receive();
    }
};
} // namespace cereals_linux
