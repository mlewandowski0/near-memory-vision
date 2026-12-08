#pragma once

// Host-side ABI for the optional CEREALS_ACTIVITY_MONITOR image.
//
// Read32/Write32 must perform ordered device-MMIO accesses. The production
// Linux Xil_In32/Xil_Out32 backend brackets volatile accesses with `dmb sy` on
// AArch64; this class deliberately does not pretend that a C++ compiler fence
// alone orders MMIO.

#include <chrono>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace cereals_activity {

constexpr uint32_t kRegCommandStatus = 8;
constexpr uint32_t kRegData = 9;
constexpr uint32_t kMagic = 0xC5000000u;
constexpr uint32_t kStart = kMagic | (1u << 20);
constexpr uint32_t kStop = kMagic | (2u << 20);
constexpr uint32_t kSelect = kMagic | (3u << 20);
constexpr uint32_t kLatchTimestamp = kMagic | (4u << 20);

constexpr uint32_t kSignatureMask = 0xff000000u;
constexpr uint32_t kSignature = 0xc5000000u;
constexpr uint32_t kSnapshotValid = 1u << 18;
constexpr uint32_t kRunning = 1u << 17;
constexpr uint32_t kOverflow = 1u << 16;
constexpr uint32_t kProtocolError = 1u << 15;
constexpr uint32_t kReadReady = 1u << 14;
constexpr uint32_t kReadGenerationMask = 0xffu << 6;
constexpr uint32_t kTimestampGenerationMask = 0x3fu;
constexpr uint16_t kTraceBase = 0x0100;

struct Bin {
  uint32_t active = 0;
  uint32_t length = 0;
};

struct Snapshot {
  uint64_t start_cycle = 0;
  uint64_t stop_cycle = 0;
  uint64_t elapsed_cycles = 0;
  uint64_t active_cycles = 0;
  uint32_t bin_log2 = 0;
  uint32_t trace_depth = 0;
  std::vector<Bin> bins;
};

struct CommandBracket {
  uint64_t host_before_ns = 0;
  uint64_t host_after_ns = 0;
};

struct TimestampAnchor : CommandBracket {
  uint64_t fpga_cycle = 0;
};

inline uint64_t host_now_ns() {
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch()).count());
}

template <typename Read32, typename Write32>
class Profiler {
 public:
  Profiler(Read32 read32, Write32 write32, uint32_t max_polls = 1000000)
      : read_(std::move(read32)), write_(std::move(write32)),
        max_polls_(max_polls) {}

  uint32_t status() const { return read_(kRegCommandStatus); }

  bool available() const {
    return (status() & kSignatureMask) == kSignature;
  }

  CommandBracket start() {
    require_available();
    CommandBracket result;
    result.host_before_ns = host_now_ns();
    write_(kRegCommandStatus, kStart);
    const uint32_t value = poll([](uint32_t s) { return s & kRunning; });
    result.host_after_ns = host_now_ns();
    reject_error(value, "START");
    return result;
  }

  CommandBracket stop() {
    CommandBracket result;
    result.host_before_ns = host_now_ns();
    write_(kRegCommandStatus, kStop);
    const uint32_t value = poll([](uint32_t s) {
      return (s & kSnapshotValid) && !(s & kRunning);
    });
    result.host_after_ns = host_now_ns();
    reject_error(value, "STOP");
    return result;
  }

  TimestampAnchor latch_timestamp() {
    const uint32_t before = status() & kTimestampGenerationMask;
    TimestampAnchor result;
    result.host_before_ns = host_now_ns();
    write_(kRegCommandStatus, kLatchTimestamp);
    const uint32_t value = poll([before](uint32_t s) {
      return (s & kTimestampGenerationMask) != before;
    });
    result.host_after_ns = host_now_ns();
    reject_error(value, "timestamp latch");
    result.fpga_cycle = read64(1);
    return result;
  }

  Snapshot read_snapshot() {
    const uint32_t value = status();
    reject_error(value, "snapshot read");
    if (!(value & kSnapshotValid) || (value & kRunning))
      throw std::runtime_error("activity snapshot is not frozen");

    Snapshot result;
    const uint32_t abi = select(0);
    if (abi != 0x00010000u && abi != 0x00020000u)
      throw std::runtime_error("unsupported activity-profiler ABI");
    result.start_cycle = read64(3);
    result.stop_cycle = read64(5);
    result.elapsed_cycles = read64(7);
    result.active_cycles = read64(9);
    const uint32_t stored_bins = select(11);
    const uint32_t config = select(12);
    result.trace_depth = abi == 0x00020000u ? select(13) : config >> 16;
    result.bin_log2 = (config >> 8) & 0xffu;
    if (stored_bins > result.trace_depth)
      throw std::runtime_error("activity trace has impossible bin count");

    result.bins.reserve(stored_bins);
    uint64_t length_sum = 0;
    uint64_t active_sum = 0;
    for (uint32_t index = 0; index < stored_bins; ++index) {
      const uint32_t active = select(kTraceBase + 2 * index);
      const uint32_t length = select(kTraceBase + 2 * index + 1);
      if (!length || active > length)
        throw std::runtime_error("invalid activity trace bin");
      result.bins.push_back({active, length});
      length_sum += length;
      active_sum += active;
    }
    if (result.stop_cycle - result.start_cycle != result.elapsed_cycles ||
        length_sum != result.elapsed_cycles ||
        active_sum != result.active_cycles)
      throw std::runtime_error("activity snapshot conservation failure");
    return result;
  }

 private:
  template <typename Predicate>
  uint32_t poll(Predicate done) const {
    for (uint32_t count = 0; count < max_polls_; ++count) {
      const uint32_t value = status();
      if (done(value)) return value;
    }
    throw std::runtime_error("activity-profiler MMIO acknowledgement timed out");
  }

  uint32_t select(uint32_t selector) {
    if (selector > 0xfffffu) throw std::runtime_error("activity selector out of range");
    const uint32_t before = status() & kReadGenerationMask;
    write_(kRegCommandStatus, kSelect | selector);
    const uint32_t value = poll([before](uint32_t s) {
      return (s & kReadReady) && (s & kReadGenerationMask) != before;
    });
    reject_error(value, "SELECT");
    return read_(kRegData);
  }

  uint64_t read64(uint32_t low_selector) {
    const uint64_t low = select(low_selector);
    const uint64_t high = select(low_selector + 1);
    return low | (high << 32);
  }

  void require_available() const {
    if (!available())
      throw std::runtime_error("CEREALS activity profiler is unavailable");
  }

  static void reject_error(uint32_t value, const char *operation) {
    if (value & kOverflow)
      throw std::runtime_error(std::string(operation) + ": trace overflow");
    if (value & kProtocolError)
      throw std::runtime_error(std::string(operation) + ": protocol error");
  }

  Read32 read_;
  Write32 write_;
  uint32_t max_polls_;
};

template <typename Read32, typename Write32>
Profiler<Read32, Write32> make_profiler(Read32 read32, Write32 write32,
                                       uint32_t max_polls = 1000000) {
  return Profiler<Read32, Write32>(std::move(read32), std::move(write32),
                                   max_polls);
}

}  // namespace cereals_activity
