#pragma once

// CUPTI's legacy profiling API is the interface shipped with CUDA 12.4.
// Metric configuration and evaluation are implemented in metric-host.h.
#include <cuda.h>
#include <cupti_target.h>
#include <cupti_profiler_target.h>
#include <nvperf_host.h>
#include "metric-host.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace collector_cupti {
inline void check(CUptiResult status, const char *what) {
  if (status != CUPTI_SUCCESS) {
    const char *message = nullptr;
    cuptiGetResultString(status, &message);
    std::fprintf(stderr, "%s: %s\n", what, message ? message : "CUPTI error");
    std::exit(EXIT_FAILURE);
  }
}
inline void check_cuda(CUresult status, const char *what) {
  if (status != CUDA_SUCCESS) {
    const char *message = nullptr;
    cuGetErrorString(status, &message);
    std::fprintf(stderr, "%s: %s\n", what, message ? message : "CUDA error");
    std::exit(EXIT_FAILURE);
  }
}

class Profile {
  static constexpr unsigned samples = 30;
  std::vector<std::string> metrics{"sm__cycles_elapsed.avg", "gpu__time_duration.sum"};
  std::vector<uint8_t> availability, config, prefix, data, scratch;
  std::string chip;

 public:
  void start() {
    std::fprintf(stderr, "CUPTI: getting current context\n");
    CUcontext context = nullptr;
    check_cuda(cuCtxGetCurrent(&context), "get CUDA context");
    if (!context) { std::fprintf(stderr, "No current CUDA context\n"); std::exit(EXIT_FAILURE); }
    CUdevice device;
    check_cuda(cuCtxGetDevice(&device), "get CUDA device");
    CUpti_Profiler_Initialize_Params init = {CUpti_Profiler_Initialize_Params_STRUCT_SIZE};
    std::fprintf(stderr, "CUPTI: initializing profiler\n");
    check(cuptiProfilerInitialize(&init), "initialize CUPTI profiler");
    CUpti_Device_GetChipName_Params name = {CUpti_Device_GetChipName_Params_STRUCT_SIZE};
    name.deviceIndex = device;
    std::fprintf(stderr, "CUPTI: identifying chip\n");
    check(cuptiDeviceGetChipName(&name), "get chip name");
    chip = name.pChipName;
    CUpti_Profiler_GetCounterAvailability_Params avail = {CUpti_Profiler_GetCounterAvailability_Params_STRUCT_SIZE};
    avail.ctx = context;
    std::fprintf(stderr, "CUPTI: querying counter availability\n");
    check(cuptiProfilerGetCounterAvailability(&avail), "get counter availability size");
    availability.resize(avail.counterAvailabilityImageSize);
    avail.pCounterAvailabilityImage = availability.data();
    check(cuptiProfilerGetCounterAvailability(&avail), "get counter availability");
    NVPW_InitializeHost_Params host = {NVPW_InitializeHost_Params_STRUCT_SIZE};
    std::fprintf(stderr, "CUPTI: initializing NVPerf\n");
    collector_metrics::check(NVPW_InitializeHost(&host), "initialize NVPerf host");
    std::fprintf(stderr, "CUPTI: configuring metrics for %s\n", chip.c_str());
    collector_metrics::configure(chip, metrics, availability.data(), config, prefix);
    std::fprintf(stderr, "CUPTI: preparing counter data\n");
    CUpti_Profiler_CounterDataImageOptions options = {};
    options.pCounterDataPrefix = prefix.data();
    options.counterDataPrefixSize = prefix.size();
    options.maxNumRanges = samples;
    options.maxNumRangeTreeNodes = samples;
    options.maxRangeNameLength = 128;
    CUpti_Profiler_CounterDataImage_CalculateSize_Params size = {CUpti_Profiler_CounterDataImage_CalculateSize_Params_STRUCT_SIZE};
    size.pOptions = &options;
    size.sizeofCounterDataImageOptions = CUpti_Profiler_CounterDataImageOptions_STRUCT_SIZE;
    check(cuptiProfilerCounterDataImageCalculateSize(&size), "calculate counter data size");
    data.resize(size.counterDataImageSize);
    CUpti_Profiler_CounterDataImage_Initialize_Params image = {CUpti_Profiler_CounterDataImage_Initialize_Params_STRUCT_SIZE};
    image.pOptions = &options;
    image.sizeofCounterDataImageOptions = CUpti_Profiler_CounterDataImageOptions_STRUCT_SIZE;
    image.counterDataImageSize = data.size();
    image.pCounterDataImage = data.data();
    check(cuptiProfilerCounterDataImageInitialize(&image), "initialize counter data");
    CUpti_Profiler_CounterDataImage_CalculateScratchBufferSize_Params scratch_size = {CUpti_Profiler_CounterDataImage_CalculateScratchBufferSize_Params_STRUCT_SIZE};
    scratch_size.counterDataImageSize = data.size();
    scratch_size.pCounterDataImage = data.data();
    check(cuptiProfilerCounterDataImageCalculateScratchBufferSize(&scratch_size), "calculate scratch size");
    scratch.resize(scratch_size.counterDataScratchBufferSize);
    CUpti_Profiler_CounterDataImage_InitializeScratchBuffer_Params init_scratch = {CUpti_Profiler_CounterDataImage_InitializeScratchBuffer_Params_STRUCT_SIZE};
    init_scratch.counterDataImageSize = data.size();
    init_scratch.pCounterDataImage = data.data();
    init_scratch.counterDataScratchBufferSize = scratch.size();
    init_scratch.pCounterDataScratchBuffer = scratch.data();
    check(cuptiProfilerCounterDataImageInitializeScratchBuffer(&init_scratch), "initialize scratch data");
    CUpti_Profiler_BeginSession_Params session = {CUpti_Profiler_BeginSession_Params_STRUCT_SIZE};
    session.ctx = context;
    session.counterDataImageSize = data.size(); session.pCounterDataImage = data.data();
    session.counterDataScratchBufferSize = scratch.size(); session.pCounterDataScratchBuffer = scratch.data();
    session.range = CUPTI_AutoRange; session.replayMode = CUPTI_KernelReplay;
    session.maxRangesPerPass = samples; session.maxLaunchesPerPass = samples;
    std::fprintf(stderr, "CUPTI: beginning profiler session\n");
    check(cuptiProfilerBeginSession(&session), "begin profiler session");
    CUpti_Profiler_SetConfig_Params setting = {CUpti_Profiler_SetConfig_Params_STRUCT_SIZE};
    setting.ctx = context; setting.pConfig = config.data(); setting.configSize = config.size();
    std::fprintf(stderr, "CUPTI: setting profiler configuration\n");
    check(cuptiProfilerSetConfig(&setting), "set profiler configuration");
    CUpti_Profiler_EnableProfiling_Params enable = {CUpti_Profiler_EnableProfiling_Params_STRUCT_SIZE};
    enable.ctx = context;
    std::fprintf(stderr, "CUPTI: enabling profiling\n");
    check(cuptiProfilerEnableProfiling(&enable), "enable profiling");
    std::fprintf(stderr, "CUPTI: profiling launches\n");
  }

  void finish() {
    std::fprintf(stderr, "CUPTI: finishing profiling\n");
    CUpti_Profiler_DisableProfiling_Params disable = {CUpti_Profiler_DisableProfiling_Params_STRUCT_SIZE};
    check(cuptiProfilerDisableProfiling(&disable), "disable profiling");
    CUpti_Profiler_UnsetConfig_Params unset = {CUpti_Profiler_UnsetConfig_Params_STRUCT_SIZE};
    check(cuptiProfilerUnsetConfig(&unset), "unset profiler configuration");
    CUpti_Profiler_EndSession_Params end = {CUpti_Profiler_EndSession_Params_STRUCT_SIZE};
    check(cuptiProfilerEndSession(&end), "end profiler session");
    std::fprintf(stderr, "CUPTI: evaluating metrics\n");
    auto values = collector_metrics::evaluate(chip, availability.data(), data, metrics);
    if (values.size() != metrics.size() ||
        values[0].ranges.size() != samples || values[1].ranges.size() != samples) {
      std::fprintf(stderr, "CUPTI did not return %u ranges for both metrics\n", samples);
      std::exit(EXIT_FAILURE);
    }
    std::puts("sample,range,sm_cycles_elapsed_avg,gpu_time_duration_ns");
    for (unsigned i = 0; i < samples; ++i) {
      const auto &cycles = values[0].ranges[i];
      const auto &time = values[1].ranges[i];
      if (cycles.first != time.first || !std::isfinite(cycles.second) || !std::isfinite(time.second) || cycles.second <= 0 || time.second <= 0) {
        std::fprintf(stderr, "Invalid or mismatched CUPTI range %u\n", i);
        std::exit(EXIT_FAILURE);
      }
      std::printf("%u,\"%s\",%.9g,%.9g\n", i, cycles.first.c_str(), cycles.second, time.second);
    }
    CUpti_Profiler_DeInitialize_Params deinit = {CUpti_Profiler_DeInitialize_Params_STRUCT_SIZE};
    check(cuptiProfilerDeInitialize(&deinit), "deinitialize CUPTI profiler");
  }
};
} // namespace collector_cupti
