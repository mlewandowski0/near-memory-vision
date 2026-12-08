#include "linux_xilinx_compat.hpp"
#include "cereals_uapi.h"
#include "io_boost.hpp"

#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <sys/file.h>
#include <sys/ioctl.h>
#include <sys/mman.h>

namespace {

constexpr size_t kMapBytes = 65536;
#ifndef CEREALS_PPA
#define CEREALS_PPA 8
#endif
constexpr size_t kFrameBytes = 36 * CEREALS_PPA * CEREALS_PPA;   // one LDG frame: 2,304 B (8 x 8), 3,600 B (10 x 10)
static_assert(kFrameBytes <= 8192, "legacy TX and RX halves are 8 KB each");
constexpr size_t kLegacyBytes = 16384;      // TX at 0, RX at CEREALS_RX_OFFSET
constexpr uintptr_t kIoWindow = 0x9800;     // io-boost register window

inline void barrier() {
#if defined(__aarch64__)
  asm volatile("dmb sy" ::: "memory");
#else
  __sync_synchronize();
#endif
}

[[noreturn]] void fatal(const char *what) {
  std::fprintf(stderr, "CEREALS Linux backend: %s\n", what);
  std::fflush(stderr);
  std::exit(2);
}

class Context {
 public:
  Context() {
    lock_fd_ = open("/run/lock/cereals.lock", O_CREAT | O_RDWR | O_CLOEXEC, 0600);
    if (lock_fd_ < 0 || flock(lock_fd_, LOCK_EX | LOCK_NB))
      throw std::runtime_error("CEREALS lock busy");
    fd_ = open("/dev/cereals", O_RDWR | O_CLOEXEC);
    if (fd_ < 0)
      throw std::runtime_error("/dev/cereals: " + std::string(std::strerror(errno)));
    // io-boost modules also report the TX size and the cacheable RX buffer.
    cereals_info2 info2{};
    if (!ioctl(fd_, CEREALS_GET_INFO2, &info2)) {
      info_.dma_address = info2.dma_address;
      info_.clock0_hz = info2.clock0_hz;
      info_.clock1_hz = info2.clock1_hz;
      info_.buffer_bytes = info2.buffer_bytes;
      info_.abi_version = 1;
      rx_dma_address_ = info2.rx_dma_address;
      rx_bytes_ = info2.rx_bytes;
    } else if (ioctl(fd_, CEREALS_GET_INFO, &info_)) {
      throw std::runtime_error("CEREALS_GET_INFO failed");
    }
    if (info_.abi_version != 1 || info_.buffer_bytes < CEREALS_RX_OFFSET + kFrameBytes ||
        info_.dma_address + info_.buffer_bytes > 0x80000000ull)
      throw std::runtime_error("unexpected CEREALS DMA ABI/range");
    ctrl_ = static_cast<volatile uint32_t *>(map(kMapBytes, CEREALS_CTRL_MAP));
    dma_ = static_cast<volatile uint32_t *>(map(kMapBytes, CEREALS_DMA_MAP));
    buffer_ = static_cast<uint8_t *>(map(info_.buffer_bytes, 0));
    if (rx_bytes_) rxc_ = static_cast<uint8_t *>(map(rx_bytes_, CEREALS_RXC_MAP));
    if (ctrl_[5] != 42) throw std::runtime_error("wrong FPGA ID");
    dw(0, 4);
    wait_until([&] { return !(dr(0) & 4u); }, "DMA reset");
    dw(0, 1);
    dw(0x30, 1);
    std::printf("[LINUX] /dev/cereals ABI %u, clocks %.3f/%.3f MHz\n",
                info_.abi_version, info_.clock0_hz / 1e6, info_.clock1_hz / 1e6);
  }

  ~Context() {
    if (ctrl_) munmap(const_cast<uint32_t *>(ctrl_), kMapBytes);
    if (dma_) munmap(const_cast<uint32_t *>(dma_), kMapBytes);
    if (buffer_) munmap(buffer_, info_.buffer_bytes);
    if (rxc_) munmap(rxc_, rx_bytes_);
    if (fd_ >= 0) close(fd_);
    if (lock_fd_ >= 0) close(lock_fd_);
  }

  // CEREALS_LITE_BARRIERS (final2, opt-in): no barriers around the accelerator's own registers (instruction words,
  // control, the io-boost window).  They are one device mapping, so the CPU keeps their order; the DMA paths keep
  // their barriers (dr / dw, and the explicit one before a transfer starts).
  uint32_t ctrl_read(uintptr_t byte_address) const {
#ifdef CEREALS_LITE_BARRIERS
    return ctrl_[byte_address / 4];
#else
    barrier();
    const uint32_t value = ctrl_[byte_address / 4];
    barrier();
    return value;
#endif
  }

  void ctrl_write(uintptr_t byte_address, uint32_t value) {
#ifdef CEREALS_LITE_BARRIERS
    ctrl_[byte_address / 4] = value;
#else
    barrier();
    ctrl_[byte_address / 4] = value;
    barrier();
#endif
  }

  int start(UINTPTR user_buffer, uint32_t bytes, int direction) {
    if (bytes == 0 || bytes > kFrameBytes) return XST_FAILURE;
    Channel &channel = direction == XAXIDMA_DMA_TO_DEVICE ? tx_ : rx_;
    if (channel.active) return XST_FAILURE;
    channel.user_buffer = user_buffer;
    channel.bytes = bytes;
    channel.active = true;
    mm2s_ready_ = s2mm_ready_ = false;     // the legacy path rewrites every DMA register
    if (direction == XAXIDMA_DMA_TO_DEVICE) {
      std::memcpy(buffer_, reinterpret_cast<const void *>(user_buffer), bytes);
      barrier();
      dw(4, 0x7000);
      dw(0x18, static_cast<uint32_t>(info_.dma_address));
      dw(0x1c, 0);
      dw(0x28, bytes);
    } else {
      std::memset(buffer_ + CEREALS_RX_OFFSET, 0xcd, bytes);
      barrier();
      dw(0x34, 0x7000);
      dw(0x48, static_cast<uint32_t>(info_.dma_address + CEREALS_RX_OFFSET));
      dw(0x4c, 0);
      dw(0x58, bytes);
    }
    return XST_SUCCESS;
  }

  int busy(int direction) {
    Channel &channel = direction == XAXIDMA_DMA_TO_DEVICE ? tx_ : rx_;
    if (!channel.active) return 0;
    const unsigned base = direction == XAXIDMA_DMA_TO_DEVICE ? 0 : 0x30;
    const uint32_t status = dr(base + 4);
    if (status & 0x770u) fatal("AXI DMA reported an error");
    if (!(status & 0x1000u)) return 1;
    dw(base + 4, 0x1000);
    if (direction == XAXIDMA_DEVICE_TO_DMA) {
      barrier();
      std::memcpy(reinterpret_cast<void *>(channel.user_buffer),
                  buffer_ + CEREALS_RX_OFFSET, channel.bytes);
    }
    channel.active = false;
    return 0;
  }

 private:
  struct Channel {
    UINTPTR user_buffer = 0;
    uint32_t bytes = 0;
    bool active = false;
  };

  int fd_ = -1;
  int lock_fd_ = -1;
  cereals_info info_{};
  volatile uint32_t *ctrl_ = nullptr;
  volatile uint32_t *dma_ = nullptr;
  uint8_t *buffer_ = nullptr;
  Channel tx_{};
  Channel rx_{};
  uint64_t rx_dma_address_ = 0;
  uint32_t rx_bytes_ = 0;
  uint8_t *rxc_ = nullptr;   // cacheable RX buffer (io-boost)
  bool store_busy_ = false, rx_busy_ = false;
  bool mm2s_ready_ = false, s2mm_ready_ = false;   // CEREALS_DMA_LEAN
  uint32_t mm2s_src_ = 0;

 public:
  // ---------------------------------------------------------- io-boost --
  uint8_t *tx_zero_copy() { return buffer_ + kLegacyBytes; }
  uint32_t tx_zero_copy_bytes() const {
    return info_.buffer_bytes > kLegacyBytes ? uint32_t(info_.buffer_bytes - kLegacyBytes) : 0;
  }
  uint8_t *rx_cached() { return rxc_; }
  uint32_t rx_cached_bytes() const { return rx_bytes_; }
  void io_write(unsigned reg, uint32_t value) { ctrl_write(kIoWindow + 4 * reg, value); }
  uint32_t io_read(unsigned reg) const { return ctrl_read(kIoWindow + 4 * reg); }

  void store_load(uint32_t store_byte, uint32_t tx_offset, uint32_t bytes) {
    if ((store_byte | tx_offset | bytes) & 31u) fatal("store_load: 32-byte alignment");
    if (bytes == 0 || uint64_t(tx_offset) + bytes > tx_zero_copy_bytes()) fatal("store_load: range");
    if (tx_.active || store_busy_) fatal("store_load: MM2S busy");
    io_write(iob::STORE_WPTR, store_byte / 16);
    barrier();
#ifdef CEREALS_DMA_LEAN
    // final2, opt-in: the control and high-address registers once, the source address only when it changes
    const uint32_t src = static_cast<uint32_t>(info_.dma_address + kLegacyBytes + tx_offset);
    if (!mm2s_ready_) { dw(4, 0x7000); dw(0x1c, 0); mm2s_ready_ = true; mm2s_src_ = ~src; }
    if (src != mm2s_src_) { dw(0x18, src); mm2s_src_ = src; }
#else
    dw(4, 0x7000);
    dw(0x18, static_cast<uint32_t>(info_.dma_address + kLegacyBytes + tx_offset));
    dw(0x1c, 0);
#endif
    dw(0x28, bytes);
    store_busy_ = true;
  }
  void store_wait() {
    if (!store_busy_) return;
    wait_until([&] {
      const uint32_t status = dr(4);
      if (status & 0x770u) fatal("AXI DMA MM2S error");
      return (status & 0x1000u) != 0;
    }, "store DMA");
    dw(4, 0x1000);
    store_busy_ = false;
  }
  void rx_arm(uint32_t max_bytes) {
    if (!rxc_) fatal("rx_arm: load the module with rx_bytes");
    if (max_bytes == 0 || max_bytes > rx_bytes_ || (max_bytes & 15u)) fatal("rx_arm: size");
    if (rx_.active || rx_busy_) fatal("rx_arm: S2MM busy");
    barrier();
#ifdef CEREALS_DMA_LEAN
    if (!s2mm_ready_) {                     // final2, opt-in: the destination never changes
      dw(0x34, 0x7000); dw(0x48, static_cast<uint32_t>(rx_dma_address_)); dw(0x4c, 0); s2mm_ready_ = true;
    }
#else
    dw(0x34, 0x7000);
    dw(0x48, static_cast<uint32_t>(rx_dma_address_));
    dw(0x4c, 0);
#endif
    dw(0x58, max_bytes);
    rx_busy_ = true;
  }
  uint32_t rx_wait() {
    if (!rx_busy_) return 0;
    wait_until([&] {
      const uint32_t status = dr(0x34);
      if (status & 0x770u) fatal("AXI DMA S2MM error");
      return (status & 0x1000u) != 0;
    }, "output DMA");
    dw(0x34, 0x1000);
    rx_busy_ = false;
    const uint32_t n = dr(0x58);             // bytes actually received (TLAST)
#if defined(__aarch64__)
    // The RX buffer is cacheable: drop any line cached before or during the
    // transfer so the CPU reads what the DMA wrote.
    for (uint32_t off = 0; off < n; off += 64)
      asm volatile("dc civac, %0" ::"r"(rxc_ + off) : "memory");
    asm volatile("dsb sy" ::: "memory");
#endif
    return n;
  }
  template <typename Predicate>
  void wait_until_public(Predicate p, const char *name) { wait_until(p, name); }
 private:

  void *map(size_t bytes, off_t offset) {
    void *p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, offset);
    if (p == MAP_FAILED)
      throw std::runtime_error("mmap: " + std::string(std::strerror(errno)));
    return p;
  }

  uint32_t dr(unsigned byte_offset) const {
    barrier();
    const uint32_t value = dma_[byte_offset / 4];
    barrier();
    return value;
  }

  void dw(unsigned byte_offset, uint32_t value) {
    barrier();
    dma_[byte_offset / 4] = value;
    barrier();
  }

  template <typename Predicate>
  void wait_until(Predicate predicate, const char *name) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!predicate()) {
      if (std::chrono::steady_clock::now() > deadline)
        throw std::runtime_error(std::string(name) + " timed out");
    }
  }
};

Context &context() {
  static Context c;
  return c;
}

}  // namespace

namespace iob {
bool available() {
  try { return context().io_read(VERSION) == kVersion; }
  catch (const std::exception &e) { fatal(e.what()); }
}
uint8_t *tx_buffer() { return context().tx_zero_copy(); }
uint32_t tx_bytes() { return context().tx_zero_copy_bytes(); }
const uint8_t *rx_buffer() { return context().rx_cached(); }
uint32_t rx_bytes() { return context().rx_cached_bytes(); }
void io_write(unsigned reg, uint32_t value) { context().io_write(reg, value); }
uint32_t io_read(unsigned reg) { return context().io_read(reg); }
void enable_store_mode(bool on) { context().io_write(IO_CTRL, on ? 3u : 0u); }
void store_load(uint32_t store_byte, uint32_t tx_offset, uint32_t bytes) {
  context().store_load(store_byte, tx_offset, bytes);
}
void store_wait() { context().store_wait(); }
void list_start(uint32_t list_word32) { context().io_write(LIST_START, list_word32); }
bool list_done() {
  const uint32_t s = context().io_read(LIST_STATUS);
  if (s & 4u) fatal("command list: bad opcode");
  return (s & 2u) != 0;
}
void list_wait() { context().wait_until_public([] { return list_done(); }, "command list"); }
void rx_arm(uint32_t max_bytes) { context().rx_arm(max_bytes); }
uint32_t rx_wait() { return context().rx_wait(); }
}  // namespace iob

extern "C" uint32_t Xil_In32(uintptr_t address) {
  try { return context().ctrl_read(address); }
  catch (const std::exception &e) { fatal(e.what()); }
}

extern "C" void Xil_Out32(uintptr_t address, uint32_t value) {
  try { context().ctrl_write(address, value); }
  catch (const std::exception &e) { fatal(e.what()); }
}

extern "C" XAxiDma_Config *XAxiDma_LookupConfig(uintptr_t) {
  try { (void)context(); }
  catch (const std::exception &e) { fatal(e.what()); }
  static XAxiDma_Config config{};
  return &config;
}

extern "C" int XAxiDma_CfgInitialize(XAxiDma *, XAxiDma_Config *) {
  return XST_SUCCESS;
}

extern "C" int XAxiDma_HasSg(XAxiDma *) { return 0; }

extern "C" int XAxiDma_SimpleTransfer(XAxiDma *, UINTPTR buffer, uint32_t bytes,
                                       int direction) {
  try { return context().start(buffer, bytes, direction); }
  catch (const std::exception &e) { fatal(e.what()); }
}

extern "C" int XAxiDma_Busy(XAxiDma *, int direction) {
  try { return context().busy(direction); }
  catch (const std::exception &e) { fatal(e.what()); }
}
