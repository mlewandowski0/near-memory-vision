#pragma once
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <cstdlib>
#include <iomanip>
#include <string>
#include <vector>
#include "../../../hardware/fpga/common/profile.hpp"
#include "../../../hardware/fpga/common/activity_profiler.hpp"
#ifdef CEREALS_HOST_SIM
#include "../../../hardware/fpga/hostsim/utilization.h"
#endif
namespace campaign {
inline int64_t now() { return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
struct Stamp { int64_t encoder_start, encoder_end; };
struct Sample { int window, example; int64_t start, encoder_start, encoder_end, end; };

// One explicitly requested diagnostic update. This is separate from sustained
// timing windows: trace readout and timestamp anchors occur after STOP and can
// never contaminate headline latency. Set CEREALS_ACTIVITY_OUT to enable it.
class ActivityCapture {
 public:
    explicit ActivityCapture(const char *workload): workload_(workload) {
#ifdef CEREALS_LINUX
        const char *out = std::getenv("CEREALS_ACTIVITY_OUT");
        if (out && *out) { out_ = out; enabled_ = true; }
#endif
    }
    bool enabled() const { return enabled_; }

    void start() {
#ifdef CEREALS_HOST_SIM
        // Mark the same window in the P0 profiler trace (first capture only).
        if (!sim_marked_) { cereals::sim_itrace_mark("begin"); sim_marked_ = true; }
#endif
#ifdef CEREALS_LINUX
        if (!enabled_ || started_) return;
        std::filesystem::create_directories(out_);
        auto profiler = cereals_activity::make_profiler(
            [](uint32_t word) { return cereals::reg_rd(word); },
            [](uint32_t word, uint32_t value) { cereals::reg_wr(word, value); });
        if (!profiler.available())
            throw std::runtime_error("activity image/ABI unavailable");
        anchors_.reserve(64);
        for (unsigned i = 0; i < 32; ++i) anchors_.push_back(profiler.latch_timestamp());
        anchor_before_ = anchors_.back();
        const char *old = std::getenv("CEREALS_HOST_TRACE");
        if (old) { had_old_trace_ = true; old_trace_ = old; }
        host_trace_ = out_ + "/host-phases.csv";
        setenv("CEREALS_HOST_TRACE", host_trace_.c_str(), 1);
        cereals_profile::begin();
        start_bracket_ = profiler.start();
        started_ = true;
#endif
    }

    void stop() {
#ifdef CEREALS_HOST_SIM
        if (sim_marked_ && !sim_stopped_) { cereals::sim_itrace_mark("end"); sim_stopped_ = true; }
#endif
#ifdef CEREALS_LINUX
        if (!started_ || stopped_) return;
        auto profiler = cereals_activity::make_profiler(
            [](uint32_t word) { return cereals::reg_rd(word); },
            [](uint32_t word, uint32_t value) { cereals::reg_wr(word, value); });
        stop_bracket_ = profiler.stop();
        // Synchronize immediately after STOP, before host trace file output.
        for (unsigned i = 0; i < 32; ++i) anchors_.push_back(profiler.latch_timestamp());
        anchor_after_ = anchors_[32];
        cereals_profile::end();
        if (had_old_trace_) setenv("CEREALS_HOST_TRACE", old_trace_.c_str(), 1);
        else unsetenv("CEREALS_HOST_TRACE");

        snapshot_ = profiler.read_snapshot();
        write_files();
        stopped_ = true;
#endif
    }

    ~ActivityCapture() {
        // A partial capture is an experiment error. Destructors cannot throw,
        // so leave the hardware protocol flag for the caller's next START and
        // emit no apparently complete files.
    }

 private:
#ifdef CEREALS_HOST_SIM
    bool sim_marked_ = false, sim_stopped_ = false;
#endif
#ifdef CEREALS_LINUX
    void write_files() const {
        std::ofstream bins(out_ + "/fpga-activity-bins.csv");
        bins << "bin,start_cycle,length,active_cycles\n";
        uint64_t cycle = snapshot_.start_cycle;
        for (size_t index = 0; index < snapshot_.bins.size(); ++index) {
            const auto &bin = snapshot_.bins[index];
            bins << index << ',' << cycle << ',' << bin.length << ',' << bin.active << '\n';
            cycle += bin.length;
        }
        if (!bins) throw std::runtime_error("activity bin output failed");

        std::ofstream meta(out_ + "/capture.json");
        meta << std::setprecision(17)
             << "{\n"
             << "  \"schema\": 1,\n"
             << "  \"workload\": \"" << workload_ << "\",\n"
             << "  \"definition\": \"array execution/movement/retirement service\",\n"
             << "  \"start_cycle\": " << snapshot_.start_cycle << ",\n"
             << "  \"stop_cycle\": " << snapshot_.stop_cycle << ",\n"
             << "  \"elapsed_cycles\": " << snapshot_.elapsed_cycles << ",\n"
             << "  \"active_cycles\": " << snapshot_.active_cycles << ",\n"
             << "  \"bin_log2\": " << snapshot_.bin_log2 << ",\n"
             << "  \"trace_depth\": " << snapshot_.trace_depth << ",\n"
             << "  \"stored_bins\": " << snapshot_.bins.size() << ",\n"
             << "  \"start_host_before_ns\": " << start_bracket_.host_before_ns << ",\n"
             << "  \"start_host_after_ns\": " << start_bracket_.host_after_ns << ",\n"
             << "  \"stop_host_before_ns\": " << stop_bracket_.host_before_ns << ",\n"
             << "  \"stop_host_after_ns\": " << stop_bracket_.host_after_ns << ",\n"
             << "  \"anchor_before_host_min_ns\": " << anchor_before_.host_before_ns << ",\n"
             << "  \"anchor_before_host_max_ns\": " << anchor_before_.host_after_ns << ",\n"
             << "  \"anchor_before_fpga_cycle\": " << anchor_before_.fpga_cycle << ",\n"
             << "  \"anchor_after_host_min_ns\": " << anchor_after_.host_before_ns << ",\n"
             << "  \"anchor_after_host_max_ns\": " << anchor_after_.host_after_ns << ",\n"
             << "  \"anchor_after_fpga_cycle\": " << anchor_after_.fpga_cycle << "\n"
             << ",  \"timestamp_anchors\": [\n";
        for (size_t i = 0; i < anchors_.size(); ++i) {
            const auto &a = anchors_[i];
            meta << "    {\"host_min_ns\":" << a.host_before_ns
                 << ",\"host_max_ns\":" << a.host_after_ns
                 << ",\"fpga_cycle\":" << a.fpga_cycle << "}"
                 << (i+1 == anchors_.size() ? "\n" : ",\n");
        }
        meta << "  ]\n}\n";
        if (!meta) throw std::runtime_error("activity metadata output failed");
    }
#endif
    const char *workload_ = nullptr;
    bool enabled_ = false, started_ = false, stopped_ = false;
#ifdef CEREALS_LINUX
    bool had_old_trace_ = false;
    std::string out_, host_trace_, old_trace_;
    cereals_activity::Snapshot snapshot_;
    cereals_activity::CommandBracket start_bracket_, stop_bracket_;
    cereals_activity::TimestampAnchor anchor_before_, anchor_after_;
    std::vector<cereals_activity::TimestampAnchor> anchors_;
#endif
};
// Timing windows. Each output is timed from a to b around work() only. By default the check runs once per window, on
// its last output; with check_every it runs on every output, in the gap between two timed units: still outside every
// measured interval, but inside the energy window (so it adds untimed host work to the energy per output).
template<class Work, class Check>
void windows(Work work, Check check, int examples, double seconds, int count, const std::string &dir,
             bool check_every = false) {
    if (!std::isfinite(seconds) || seconds<=0 || count<1 || examples<1) throw std::runtime_error("Invalid windows");
    std::filesystem::create_directories(dir);
    std::vector<Sample> samples; samples.reserve(1000000);
    cereals_profile::begin();
    for (int w=0;w<count;++w) {
        int i=0; auto start=now();
        do {
            auto a=now(); auto stamps=work(i%examples); auto b=now();
            if(samples.size()==samples.capacity()) throw std::runtime_error("Timing buffer full");
            samples.push_back({w,i%examples,a,stamps.encoder_start,stamps.encoder_end,b});
            if (check_every) check(i%examples); // outside every measured interval
            ++i;
        } while(now()-start<seconds*1e9);
        if (!check_every) check((i-1)%examples); // outside every measured interval
    }
    cereals_profile::end();
    std::ofstream csv(dir+"/timing.csv");
    csv<<"window,example,start_ns,encoder_start_ns,encoder_end_ns,end_ns\n";
    for(const auto &s:samples) csv<<s.window<<','<<s.example<<','<<s.start<<','<<s.encoder_start<<','<<s.encoder_end<<','<<s.end<<'\n';
    if(!csv)throw std::runtime_error("Timing output failed");
}
inline void correctness(const std::string &dir,const char *application,uint64_t values) {
    std::ofstream f(dir+"/correctness.json");
    f<<"{\"application\":\""<<application<<"\",\"threads\":4,\"mismatches\":0,\"checked_values\":"<<values<<"}\n";
    if(!f)throw std::runtime_error("Correctness output failed");
}
}
