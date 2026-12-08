#pragma once
// Optional instruction-stream accounting, never a hardware activity monitor.
// CEREALS_SIM_PROFILE names the output CSV. Begin/end exclude setup/warmup.
namespace cereals {
void sim_utilization_begin();
void sim_utilization_end();
}

namespace cereals {
// Labels are captured at submission, including commands drained in a later scope.
int sim_profile_stage(int stage);
struct SimStage {
  int previous;
  explicit SimStage(int id): previous(sim_profile_stage(id)) {}
  ~SimStage() { sim_profile_stage(previous); }
};
}

#include <cstdint>
namespace cereals {
// Per emitted instruction: 1=ordinary neighborhood/layout, 2=boundary repair.
// Propagates labels through the existing driver's inserted hazard guards.
void sim_profile_kernel_movement(int id, const uint32_t *words, const int *labels, int n);
}

namespace cereals {
// Region tags for the P0 profiler (CEREALS_SIM_ITRACE). Observation only.
enum SimRegion { REGION_UNTAGGED = 0, REGION_COMPUTE = 1, REGION_BOUNDARY = 2, REGION_VPRED = 3,
                 REGION_REPLICATE = 4, REGION_IO = 5, REGION_HOST_SYNC = 6 };
// Scoped default region for every launch submitted while it is active.
int sim_profile_region(int region);
struct SimRegionScope {
  int previous;
  explicit SimRegionScope(int region): previous(sim_profile_region(region)) {}
  ~SimRegionScope() { sim_profile_region(previous); }
};
// Per-word region codes for a cached kernel; a nonzero code overrides the scope.
void sim_profile_kernel_regions(int id, const uint32_t *words, const int *labels, int n);
// Measurement-boundary marker in the profiler trace ("begin"/"end").
void sim_itrace_mark(const char *label);
}
