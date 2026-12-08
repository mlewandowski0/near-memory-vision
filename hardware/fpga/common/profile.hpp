#pragma once
// Buffered HOST API intervals, not device activity. Nested/overlapping spans
// must never be summed as exclusive wall time. No synchronization is introduced.
#if defined(CEREALS_LINUX) || defined(CEREALS_HOST_SIM)
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
namespace cereals_profile {
enum HostPhaseKind : int {
    OUTSIDE = 0,
    ALGORITHM = 1,
    RUNTIME = 2,
    WAIT = 3,
};
struct Context {
    int workload = -1, stage = -1, kernel = -1, purpose = -1;
    int host_phase = OUTSIDE;
};
inline Context context;
struct Label {
    Context old;
    Label(int workload, int stage, int purpose = -1): old(context) {
        context.workload = workload; context.stage = stage; context.purpose = purpose;
    }
    ~Label() { context = old; }
};
struct Kernel {
    int old;
    explicit Kernel(int address): old(context.kernel) { context.kernel = address; }
    ~Kernel() { context.kernel = old; }
};
struct Event { Context id; const char *api; uint64_t start, end, bytes; int direction; };
inline std::vector<Event> events;
inline bool active = false;
inline uint64_t dropped = 0;
inline uint64_t now() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
inline void begin() {
    if (!std::getenv("CEREALS_HOST_TRACE")) return;
    events.clear(); events.reserve(1000000); dropped = 0; active = true;
}
struct Interval {
    Event event{}; bool enabled;
    Interval(const char *api, uint64_t bytes = 0, int direction = 0): enabled(active) {
        if (enabled) event = {context, api, now(), 0, bytes, direction};
    }
    void finish() {
        if (!enabled) return;
        event.end = now();
        if (events.size() == events.capacity()) ++dropped;
        else events.push_back(event);
        enabled = false;
    }
    ~Interval() { finish(); }
};
// Phase scopes are local timestamp records. They do not perform MMIO. Nested
// WAIT scopes override enclosing ALGORITHM/RUNTIME spans during offline stack
// reconstruction; the outer span remains present so its phase resumes after
// the wait without another device transaction.
inline int set_host_phase(int value) {
    const int old = context.host_phase;
    context.host_phase = value;
    return old;
}
struct PhaseLabel {
    int old;
    explicit PhaseLabel(HostPhaseKind value): old(set_host_phase(value)) {}
    ~PhaseLabel() { context.host_phase = old; }
};
struct Phase {
    int old;
    Interval interval;
    explicit Phase(HostPhaseKind value)
        : old(set_host_phase(value)), interval("host_phase") {}
    ~Phase() { interval.finish(); context.host_phase = old; }
};
inline void end() {
    if (!active) return;
    active = false;
    const char *path = std::getenv("CEREALS_HOST_TRACE");
    FILE *f = std::fopen(path, "w");
    if (!f) { std::perror(path); std::exit(2); }
    std::fprintf(f,"workload,stage,kernel,purpose,host_phase,api,start_ns,end_ns,bytes,direction\n");
    for (const auto &e: events)
        std::fprintf(f,"%d,%d,%d,%d,%d,%s,%llu,%llu,%llu,%d\n",e.id.workload,e.id.stage,
            e.id.kernel,e.id.purpose,e.id.host_phase,e.api,(unsigned long long)e.start,
            (unsigned long long)e.end,(unsigned long long)e.bytes,e.direction);
    if (std::fclose(f) || dropped) {
        std::fprintf(stderr,"Incomplete host trace: %llu dropped events\n",(unsigned long long)dropped);
        std::exit(2);
    }
}
}
#else
namespace cereals_profile {
enum HostPhaseKind : int { OUTSIDE = 0, ALGORITHM = 1, RUNTIME = 2, WAIT = 3 };
struct Label { Label(int,int,int = -1) {} };
struct Kernel { explicit Kernel(int) {} };
struct Interval { Interval(const char*, unsigned long long = 0, int = 0) {} void finish() {} };
struct PhaseLabel { explicit PhaseLabel(HostPhaseKind) {} };
struct Phase { explicit Phase(HostPhaseKind) {} };
inline void begin() {} inline void end() {}
}
#endif
