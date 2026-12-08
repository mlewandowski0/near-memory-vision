// Binary bridge used by test_hostsim_isa_differential.py.
// It deliberately exposes only host-simulator debug hooks; deployed software
// still reaches architectural state exclusively through driver.h.
#include "driver.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

namespace {
constexpr std::size_t kPlanes = 1024;
constexpr std::size_t kPes = cereals::TOTAL_PES;
constexpr std::size_t kDataWords = 1024;
constexpr uint32_t kMagic = 0x43455244u;  // "CERD"

struct Header {
  uint32_t magic;
  uint32_t program_words;
  uint32_t flags;
};

template <typename T>
void read_exact(std::ifstream &in, T *dst, std::size_t count, const char *what) {
  in.read(reinterpret_cast<char *>(dst), std::streamsize(sizeof(T) * count));
  if (!in) {
    std::fprintf(stderr, "short differential input while reading %s\n", what);
    std::exit(2);
  }
}

template <typename T>
void write_exact(std::ofstream &out, const T *src, std::size_t count) {
  out.write(reinterpret_cast<const char *>(src), std::streamsize(sizeof(T) * count));
  if (!out) {
    std::fprintf(stderr, "failed to write differential output\n");
    std::exit(3);
  }
}
}  // namespace

int main(int argc, char **argv) {
  if (argc != 3) {
    std::fprintf(stderr, "usage: %s INPUT OUTPUT\n", argv[0]);
    return 2;
  }
  std::ifstream in(argv[1], std::ios::binary);
  if (!in) return 2;

  Header header{};
  read_exact(in, &header, 1, "header");
  if (header.magic != kMagic || header.program_words == 0 || header.program_words > 8192)
    return 2;

  std::vector<uint32_t> program(header.program_words);
  std::vector<uint8_t> memory(kPlanes * kPes);
  std::vector<uint8_t> predicate(kPes), capture(kPes), input(kPes);
  std::vector<uint32_t> data(kDataWords);
  read_exact(in, program.data(), program.size(), "program");
  read_exact(in, memory.data(), memory.size(), "PE memory");
  read_exact(in, predicate.data(), predicate.size(), "predicate");
  read_exact(in, capture.data(), capture.size(), "capture");
  read_exact(in, input.data(), input.size(), "input frame");
  read_exact(in, data.data(), data.size(), "data buffer");

  if (cereals::driver_init() != 0) return 4;
  cereals::sim_reset_architecture();
  for (std::size_t plane = 0; plane < kPlanes; ++plane)
    cereals::sim_set_plane((int)plane, memory.data() + plane * kPes);
  cereals::sim_set_predicate(predicate.data());
  cereals::sim_set_capture(capture.data());
  if (header.flags & 1u) {
    std::memcpy(reinterpret_cast<uint8_t *>(cereals::tx_buf), input.data(), kPes);
    cereals::dma_send();
  }
  for (std::size_t slot = 0; slot < kDataWords; ++slot)
    cereals::reg_wr(cereals::REG_INSTR + CEREALS_IMEM_WORDS + (uint32_t)slot, data[slot]);

  cereals::upload_raw(program.data(), (int)program.size());
  cereals::execute();

  std::ofstream out(argv[2], std::ios::binary | std::ios::trunc);
  if (!out) return 3;
  for (std::size_t plane = 0; plane < kPlanes; ++plane)
    write_exact(out, cereals::sim_plane((int)plane), kPes);
  write_exact(out, cereals::sim_predicate(), kPes);
  write_exact(out, cereals::sim_capture(), kPes);
  for (std::size_t slot = 0; slot < kDataWords; ++slot) {
    const uint32_t value = cereals::sim_data_word((int)slot);
    write_exact(out, &value, 1);
  }
  return 0;
}
