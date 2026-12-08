// A53 harness driver: the main() of every Arm Cortex-A53 baseline binary (software/<workload>/ARM_A53, and the
// superseded baselines in examples/baselines). Read harness.hpp first: it defines the app interface used here.
//
//   <binary> APP BUNDLE OUT THREADS verify|bench [seconds=30] [windows=5]
//
// Checks the arguments, fixes the OpenMP thread count (1 or 4; exactly that many threads or an error), creates OUT,
// runs the registered app (which verifies the whole bundle and, in bench mode, then times it), and writes
// OUT/correctness.json. Any mismatch or error exits with status 1 before correctness.json is written.
#include "harness.hpp"
#include <cmath>
#include <filesystem>
#include <iostream>
#include <omp.h>

int main(int argc, char **argv) try {
    auto known = [] { std::string s; for (const auto &a: a53::registry()) s += (s.empty() ? "" : "|") + a.name; return s; };
    if (argc < 6) throw std::runtime_error("usage: " + std::string(argv[0]) + " " + known() + " BUNDLE OUT THREADS verify|bench [seconds=30] [windows=5]");
    a53::Run run{argv[1], argv[2], argv[3], 0, argv[5], 30, 5};
    const auto app = std::find_if(a53::registry().begin(), a53::registry().end(), [&](const a53::App &a) { return a.name == run.app; });
    if (app == a53::registry().end()) throw std::runtime_error("Unknown workload " + run.app + " (this binary: " + known() + ")");
    run.threads = std::stoi(argv[4]);
    if ((run.threads != 1 && run.threads != 4) || (run.mode != "verify" && run.mode != "bench")) throw std::runtime_error("Invalid configuration");
    omp_set_dynamic(0); omp_set_num_threads(run.threads);
    int actual_threads = 0;
    #pragma omp parallel num_threads(run.threads)
    {
        #pragma omp single
        actual_threads = omp_get_num_threads();
    }
    if (actual_threads != run.threads) throw std::runtime_error("OpenMP did not create the requested thread count");
    if (argc > 6) run.seconds = std::stod(argv[6]);
    if (argc > 7) run.windows = std::stoi(argv[7]);
    if (!std::isfinite(run.seconds) || run.seconds <= 0 || run.windows < 1) throw std::runtime_error("Invalid windows");
    std::filesystem::create_directories(run.dir);

    app->main(run);   // verification, then (bench) the timing windows

    std::ofstream report(run.dir + "/correctness.json");
    report << "{\"application\":\"" << app->report_as << "\",\"threads\":" << run.threads << ",\"actual_openmp_threads\":" << actual_threads
           << ",\"checked_values\":" << a53::checked << ",\"mismatches\":0" << a53::extra_json << "}\n";
    std::cout << app->report_as << " PASS checked=" << a53::checked << " threads=" << run.threads << '\n';
} catch (const std::exception &e) { std::cerr << e.what() << '\n'; return 1; }
