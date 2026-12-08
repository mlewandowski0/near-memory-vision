// Native Linux C++ control-path probe. Run only after verifying the loaded
// image, enabled clocks and released resets. No DMA or hidden hazard padding.
#include "../sw/small_test/src/encoding.h"
#include <chrono>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <sys/file.h>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

using namespace cereals;
using Clock = std::chrono::steady_clock;
constexpr size_t map_size = 65536;
// Exact release HWH: hardware_accelerator_0/S_AXI_config at B0010000..B001FFFF.
constexpr off_t accel_base = 0xb0010000;
constexpr uint32_t imem_words = 8192;

static void barrier() {
#if defined(__aarch64__)
    asm volatile("dmb sy" ::: "memory");
#else
    __sync_synchronize();
#endif
}

class Control {
    int lock_fd = -1, mem_fd = -1;
    volatile uint32_t* regs = nullptr;
public:
    Control() {
        lock_fd = open("/run/lock/cereals.lock", O_CREAT | O_RDWR | O_CLOEXEC, 0600);
        if (lock_fd < 0 || flock(lock_fd, LOCK_EX | LOCK_NB) != 0)
            throw std::runtime_error("Cannot acquire exclusive cereals lock");
        mem_fd = open("/dev/mem", O_RDWR | O_SYNC | O_CLOEXEC);
        if (mem_fd < 0) throw std::runtime_error(std::strerror(errno));
        void* p = mmap(nullptr, map_size, PROT_READ | PROT_WRITE, MAP_SHARED, mem_fd, accel_base);
        if (p == MAP_FAILED) throw std::runtime_error(std::strerror(errno));
        regs = static_cast<volatile uint32_t*>(p);
    }
    ~Control() {
        if (regs) munmap(const_cast<uint32_t*>(regs), map_size);
        if (mem_fd >= 0) close(mem_fd);
        if (lock_fd >= 0) close(lock_fd);
    }
    Control(const Control&) = delete;
    Control& operator=(const Control&) = delete;
    uint32_t read(unsigned word) const { barrier(); auto x = regs[word]; barrier(); return x; }
    void write(unsigned word, uint32_t value) { barrier(); regs[word] = value; barrier(); }
    void execute(const std::vector<uint32_t>& words, unsigned start = 0) {
        if (words.empty() || start + words.size() > imem_words)
            throw std::runtime_error("Invalid instruction range");
        if (!(read(1) & 1)) throw std::runtime_error("Sequencer not ready before launch");
        uint32_t done = read(6);
        for (size_t i = 0; i < words.size(); ++i) write(10 + start + i, words[i]);
        // Not a dependency workaround: keep the unowned successor harmless.
        if (start + words.size() < imem_words) write(10 + start + words.size(), enc_nop());
        write(2, start);
        write(3, start + words.size());
        write(0, 3);
        auto deadline = Clock::now() + std::chrono::seconds(2);
        // Do not mistake READY from before launch for completion of a fast test.
        while (read(6) == done) {
            if (Clock::now() > deadline) throw std::runtime_error("Execution completion counter timeout");
        }
        if (read(6) != done + 1 || !(read(1) & 1))
            throw std::runtime_error("Unexpected completion counter/status");
    }
    uint32_t reduce(const std::vector<uint32_t>& seed, int base, int width, int op = 0) {
        write(0, 0x20);
        auto words = seed;
        words.push_back(enc_raw(enc_bits_checked(width), REDUCE_OP, op, 0, base));
        execute(words);
        auto deadline = Clock::now() + std::chrono::seconds(2);
        while (!(read(1) & 8)) {
            if (Clock::now() > deadline) throw std::runtime_error("Reduction timeout");
        }
        return read(4);
    }
};

static unsigned checks = 0;
static void check(const std::string& name, uint32_t got, uint32_t expected) {
    std::cout << (got == expected ? "PASS " : "FAIL ") << name << " got=" << got
              << " expected=" << expected << std::endl;
    if (got != expected) throw std::runtime_error(name + " mismatch");
    ++checks;
}

int main(int argc, char** argv) {
    if (argc != 2 || std::string(argv[1]) != "--confirm-loaded") {
        std::cerr << "Usage: control_test --confirm-loaded\n"
                     "Requires verified CEREALS bitstream, clocks and resets; root MMIO access.\n";
        return 2;
    }
    try {
        Control c;
        check("AXI ID", c.read(5), 42);
        std::cout << "STATUS=" << c.read(1) << " DONE=" << c.read(6) << std::endl;
        c.execute({enc_nop()}); check("NOP completes", c.read(1) & 1, 1);
        c.execute({enc_setp()}); check("SETP completes", c.read(1) & 1, 1);
        c.execute({enc_nop()}, 8191); check("IMEM end=8192", c.read(1) & 1, 1);
        for (int width : {1, 2, 8, 16, 31, 32}) {
            int value = width == 1 ? 1 : 3;
            check("MOVI->SUM width=" + std::to_string(width),
                  c.reduce({enc_setp(), enc_movi(64, value, width)}, 64, width), 2304u * value);
        }
        check("ADDI->SUM", c.reduce({enc_setp(), enc_movi(64, 7, 8), enc_addi(64, 5, 8)}, 64, 8), 2304 * 12);
        check("SUBI->SUM", c.reduce({enc_setp(), enc_movi(64, 7, 8), enc_subi(64, 5, 8)}, 64, 8), 2304 * 2);
        check("RED.AND", c.reduce({enc_setp(), enc_movi(64, 0x5a, 8)}, 64, 8, 1), 0x5a);
        check("RED.OR", c.reduce({enc_setp(), enc_movi(64, 0xa5, 8)}, 64, 8, 2), 0xa5);
        check("RED.XOR even parity", c.reduce({enc_setp(), enc_movi(64, 0xa5, 8)}, 64, 8, 3), 0);
        // One active PE in each patch: nonuniform predicate, not an image readback.
        check("Predicated SUM 64 PEs", c.reduce({enc_setp(), enc_movi(64, 7, 8), enc_pi_and(1, 1)}, 64, 8), 64 * 7);
        std::cout << "CONTROL PASS checks=" << checks << " (aggregate checks; no DMA/per-PE readback yet)\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "CONTROL FAIL: " << e.what() << std::endl;
        return 1;
    }
}
