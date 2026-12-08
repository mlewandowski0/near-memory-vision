#include "driver.h"
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace cereals { uint64_t sim_cycles(); }

int main(int argc, char **argv) {
  if (cereals::driver_init() != 0) return 2;
  std::vector<uint32_t> words;
  for (int i = 1; i < argc; ++i)
    words.push_back(static_cast<uint32_t>(std::strtoul(argv[i], nullptr, 16)));
  if (words.empty()) return 3;
  cereals::upload_raw(words.data(), static_cast<int>(words.size()));
  cereals::execute();
  std::printf("ISSUE_MODEL_CYCLES=%llu\n",
              static_cast<unsigned long long>(cereals::sim_cycles()));
}
