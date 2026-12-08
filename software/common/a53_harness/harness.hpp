#pragma once
// A53 harness: the interface between the shared timing / verification driver (main.cpp) and each workload's
// Arm Cortex-A53 baseline (software/<workload>/ARM_A53/app.cpp). Read this file first, then main.cpp, then one app.
//
// A workload binary is main.cpp + one app.cpp (+ its algorithm headers). The app registers one or more named apps:
//
//     static void my_app(const a53::Run &run) { ... }
//     static const a53::Registrar registered{"my-app", my_app};
//
// and main.cpp dispatches `<binary> APP BUNDLE OUT THREADS verify|bench [seconds=30] [windows=5]` to it after it has
// checked the arguments and created the requested OpenMP thread count. Every app follows the same rule:
//   1. load the bundle (inputs and expected outputs) from files;
//   2. verify: run the implementation on every unit of the bundle and compare every output value with the reference
//      through check() / ++checked (any mismatch throws, so a finished run has 0 mismatches);
//   3. only then, in bench mode, call benchmark() with the timed unit (inputs already in RAM -> outputs in RAM).
// main.cpp then writes OUT/correctness.json: application, threads, actual OpenMP threads, checked_values,
// mismatches 0, and the app's own fields (extra_json).
//
// Timing (benchmark): one complete, untimed warm-up pass over every unit of the bundle, then `windows` windows of
// `seconds` s; each window runs whole units until its time is up. Every unit's CLOCK_MONOTONIC (steady_clock) start and end, in ns, go to
// OUT/timing.csv (window, example, start_ns, encoder_start_ns, encoder_end_ns, end_ns), written after the last
// window, so no file I/O falls inside a window. run.py and summarize.py turn it into latencies and energies.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace a53 {

// ---- One invocation -------------------------------------------------------------------------------------------
struct Run {
    std::string app;        // the registered name the binary was called with
    std::string bundle;     // input / expected-output directory
    std::string dir;        // output directory (created by main.cpp)
    int threads;            // 1 or 4 (OpenMP; main.cpp has already checked that the runtime gives exactly this)
    std::string mode;       // "verify" or "bench"
    double seconds;         // per timing window
    int windows;
    bool bench() const { return mode == "bench"; }
};

using AppMain = void (*)(const Run &);

// ---- The registry (static registration: main.cpp does not know the workloads) ----------------------------------
struct App {
    std::string name;
    AppMain main;
    std::string report_as;  // the "application" written to correctness.json (default: name)
};

inline std::vector<App> &registry() {   // function-local static: safe whatever the static initialisation order
    static std::vector<App> apps;
    return apps;
}

struct Registrar {
    Registrar(const char *name, AppMain main, const char *report_as = nullptr) {
        registry().push_back({name, main, report_as ? report_as : name});
    }
};

// ---- Correctness bookkeeping (main.cpp writes it to correctness.json) -------------------------------------------
inline uint64_t checked = 0;       // values compared with a reference; every one matched
inline std::string extra_json;     // workload-specific fields, each ",\"key\":value"

template<class T> void check(const T *got, const int8_t *ref, int n, const std::string &stage) {
    for (int i = 0; i < n; ++i) { ++checked; if (got[i] != ref[i]) throw std::runtime_error(stage + " mismatch at " + std::to_string(i)); }
}

// ---- Bundle files -------------------------------------------------------------------------------------------------
template<class T> std::vector<T> read(const std::string &path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f || f.tellg() < 0 || f.tellg() % sizeof(T)) throw std::runtime_error("Invalid file: " + path);
    std::vector<T> v(size_t(f.tellg()) / sizeof(T)); f.seekg(0);
    f.read(reinterpret_cast<char *>(v.data()), v.size() * sizeof(T));
    if (!f) throw std::runtime_error("Short read: " + path);
    return v;
}

// SHA-256 of a buffer as lower-case hex (bundle identity checks; harness.cpp).
std::string sha256_hex(const void *data, size_t size);

// ---- Timing windows -----------------------------------------------------------------------------------------------
using Clock = std::chrono::steady_clock;
inline int64_t ns() { return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count(); }

// Start of the encoder part of the current unit. benchmark() sets it to the unit's start; a unit with an untimed or
// separately timed prefix (the superseded fViT app's tokeniser) may move it forward.
inline int64_t encoder_start_ns = 0;

struct Sample { int window, example; int64_t start, encoder_start, encoder_end, end; };

// work(example) runs one unit and returns the ns() at which its encoder part ended (normally its end); `examples`
// units are cycled. Before the windows, untimed, the warm-up runs units 0 .. warmup_examples - 1: by default
// (warmup_examples < 0) one full pass over the bundle, units 0 .. examples - 1 in order.
template<class F> void benchmark(F work, int examples, double seconds, int windows, const std::string &dir, int warmup_examples = -1) {
    if (warmup_examples < 0) warmup_examples = examples;
    for (int i = 0; i < warmup_examples; ++i) work(i % examples);
    std::vector<Sample> samples;
    samples.reserve(size_t(std::max(1000.0, seconds * windows * 20000)));
    for (int w = 0; w < windows; ++w) {
        int64_t start = ns(); int i = 0;
        do {
            auto t = ns(); encoder_start_ns = t; auto encoder_end = work(i % examples); auto end = ns();
            samples.push_back({w, i % examples, t, encoder_start_ns, encoder_end, end}); ++i;
        } while (ns() - start < seconds * 1e9);
    }
    std::ofstream csv(dir + "/timing.csv");
    csv << "window,example,start_ns,encoder_start_ns,encoder_end_ns,end_ns\n";
    for (auto s: samples) csv << s.window << ',' << s.example << ',' << s.start << ',' << s.encoder_start << ',' << s.encoder_end << ',' << s.end << '\n';
}

}  // namespace a53
