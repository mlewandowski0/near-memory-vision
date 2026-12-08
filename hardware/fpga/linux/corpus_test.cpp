#include "device.hpp"
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <memory>

using namespace cereals;
using namespace cereals_linux;
namespace fs = std::filesystem;
using Values = std::array<uint32_t, 2304>;

struct Window { unsigned base, bits; Values values; };
struct Case {
    std::string name;
    unsigned start;
    std::vector<Window> initial, checks;
    std::vector<std::pair<unsigned, uint32_t>> slots;
    std::vector<uint32_t> words;
};

static uint32_t u32(std::istream& f) {
    unsigned char b[4];
    if (!f.read(reinterpret_cast<char*>(b), 4)) throw std::runtime_error("Truncated fixture");
    return uint32_t(b[0]) | (uint32_t(b[1]) << 8) | (uint32_t(b[2]) << 16) | (uint32_t(b[3]) << 24);
}
static uint32_t mask(unsigned bits) { return bits == 32 ? ~0u : (1u << bits) - 1; }
static Window window(std::istream& f) {
    Window w;
    w.base = u32(f); w.bits = u32(f);
    if (w.bits < 1 || w.bits > 32 || w.base > 1024 - w.bits)
        throw std::runtime_error("Invalid fixture memory range");
    for (auto& value : w.values) {
        value = u32(f);
        if (value & ~mask(w.bits)) throw std::runtime_error("Value exceeds fixture width");
    }
    return w;
}
static Case read_case(const fs::path& path) {
    std::ifstream f(path, std::ios::binary);
    char magic[8];
    if (!f.read(magic, 8) || std::memcmp(magic, "CRLCASE1", 8))
        throw std::runtime_error("Invalid fixture magic: " + path.string());
    unsigned nn = u32(f), ni = u32(f), ns = u32(f), nw = u32(f), nc = u32(f), start = u32(f);
    if (!nn || nn > 128 || ni > 32 || ns > 64 || !nw || nw > 8192 || !nc || nc > 32 || start > 8192 - nw)
        throw std::runtime_error("Invalid fixture counts/range");
    Case c; c.start = start; c.name.resize(nn);
    if (!f.read(c.name.data(), nn)) throw std::runtime_error("Truncated case name");
    for (unsigned char ch : c.name)
        if (!((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
              (ch >= '0' && ch <= '9') || ch == '_' || ch == '-')) throw std::runtime_error("Invalid case name");
    std::array<bool, 1024> initialized{};
    for (unsigned i = 0; i < ni; ++i) {
        auto w = window(f);
        for (unsigned a = w.base; a < w.base + w.bits; ++a) {
            if (initialized[a]) throw std::runtime_error("Overlapping fixture initializers");
            initialized[a] = true;
        }
        c.initial.push_back(w);
    }
    for (unsigned i = 0; i < ns; ++i) {
        unsigned slot = u32(f); uint32_t value = u32(f);
        if (slot >= 1024) throw std::runtime_error("Invalid scalar slot");
        c.slots.emplace_back(slot, value);
    }
    for (unsigned i = 0; i < nw; ++i) c.words.push_back(u32(f));
    for (unsigned i = 0; i < nc; ++i) c.checks.push_back(window(f));
    if (f.peek() != std::char_traits<char>::eof()) throw std::runtime_error("Trailing fixture data");
    return c;
}

static void load_window(Device& d, const Window& w) {
    for (unsigned offset = 0; offset < w.bits; offset += 8) {
        Frame frame;
        for (size_t i = 0; i < frame.size(); ++i) frame[i] = w.values[i] >> offset;
        d.send(frame);
        std::vector<uint32_t> words{enc_setp()};
        for (unsigned bit = 0; bit < std::min(8u, w.bits - offset); ++bit)
            words.push_back(enc_ldg(w.base + offset + bit, bit));
        d.execute(words);
    }
}
static Values read_window(Device& d, const Window& w) {
    Values values{};
    for (unsigned offset = 0; offset < w.bits; offset += 8) {
        const unsigned bits = std::min(8u, w.bits - offset);
        std::vector<uint32_t> words{enc_setp()};
        for (unsigned bit = 0; bit < bits; ++bit) words.push_back(enc_stg(w.base + offset + bit, bit));
        d.execute(words);
        const auto frame = d.receive();
        for (size_t i = 0; i < frame.size(); ++i) values[i] |= (uint32_t(frame[i]) & mask(bits)) << offset;
    }
    return values;
}

static void health(Device& d) {
    Frame frame;
    for (size_t i = 0; i < frame.size(); ++i) frame[i] = 19 * i + (i / 48) * 11 + 7;
    d.load(960, frame);
    if (d.store(960) != frame) throw std::runtime_error("Transport health sentinel failed; stop to avoid cascaded errors");
}

int main(int argc, char** argv) {
    try {
        fs::path corpus, output;
        std::string match;
        size_t limit = 0;
        bool validate_only = false;
        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "--validate-only") validate_only = true;
            else if (i + 1 < argc && arg == "--corpus") corpus = argv[++i];
            else if (i + 1 < argc && arg == "--output") output = argv[++i];
            else if (i + 1 < argc && arg == "--match") match = argv[++i];
            else if (i + 1 < argc && arg == "--limit") limit = std::stoul(argv[++i]);
            else throw std::runtime_error("Usage: corpus_test --corpus DIR [--output NEW_DIR] [--match NAME] [--limit N] [--validate-only]");
        }
        if (!fs::is_directory(corpus)) throw std::runtime_error("Corpus directory missing");
        std::vector<fs::path> files;
        for (const auto& entry : fs::directory_iterator(corpus))
            if (entry.path().extension() == ".cerealcase" && entry.path().stem().string().find(match) != std::string::npos)
                files.push_back(entry.path());
        std::sort(files.begin(), files.end());
        if (limit && files.size() > limit) files.resize(limit);
        if (files.empty()) throw std::runtime_error("No matching cases");
        // Validate the entire selected corpus before touching accelerator state.
        for (const auto& file : files) (void)read_case(file);
        if (validate_only) { std::cout << "VALIDATED " << files.size() << " fixtures\n"; return 0; }
        if (output.empty() || !fs::create_directory(output)) throw std::runtime_error("Output must be a new directory");
        std::ofstream records(output / "cases.jsonl");
        if (!records) throw std::runtime_error("Cannot create case log");
        Device d;
        std::cout << "PL0=" << d.info.clock0_hz << " PL1=" << d.info.clock1_hz << std::endl;
        size_t passed = 0, failed = 0;
        for (size_t index = 0; index < files.size(); ++index) {
            if (index % 32 == 0) health(d);
            const auto c = read_case(files[index]);
            for (const auto& w : c.initial) load_window(d, w);
            for (const auto& [slot, value] : c.slots) d.write(8202 + slot, value);
            d.execute(c.words, c.start);
            unsigned bad_total = 0;
            for (size_t check = 0; check < c.checks.size(); ++check) {
                const auto& w = c.checks[check];
                const auto actual = read_window(d, w);
                unsigned bad = 0;
                for (size_t i = 0; i < actual.size(); ++i) if (actual[i] != w.values[i]) {
                    if (bad < 4) std::cout << "  " << c.name << " base=" << w.base << " pe=" << i
                        << " got=" << actual[i] << " expected=" << w.values[i] << '\n';
                    ++bad;
                }
                bad_total += bad;
                if (bad) {
                    std::ofstream f(output / (c.name + "_check" + std::to_string(check) + "_actual.bin"), std::ios::binary);
                    f.write(reinterpret_cast<const char*>(actual.data()), sizeof(actual));
                    if (!f) throw std::runtime_error("Cannot save failure readback");
                }
            }
            if (bad_total) ++failed; else ++passed;
            records << "{\"case\":\"" << c.name << "\",\"bad_values\":" << bad_total << "}\n";
            records.flush();
            std::cout << (bad_total ? "FAIL " : "PASS ") << c.name << " bad_values=" << bad_total << std::endl;
        }
        health(d);
        std::ofstream summary(output / "summary.json");
        summary << "{\"passed\":" << passed << ",\"failed\":" << failed << ",\"pl0_hz\":" << d.info.clock0_hz
                << ",\"pl1_hz\":" << d.info.clock1_hz << "}\n";
        if (!summary || !records) throw std::runtime_error("Cannot save complete result logs");
        std::cout << "TOTAL passed=" << passed << " failed=" << failed << std::endl;
        return failed ? 1 : 0;
    } catch (const std::exception& e) { std::cerr << "ERROR " << e.what() << std::endl; return 2; }
}
