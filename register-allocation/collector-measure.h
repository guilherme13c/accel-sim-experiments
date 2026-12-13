#pragma once

#include <cupti_activity.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

namespace collector {
constexpr unsigned samples = 30;
constexpr unsigned warmups = 5;

inline void check_activity(CUptiResult status, const char *operation) {
  if (status == CUPTI_SUCCESS)
    return;
  const char *message = nullptr;
  cuptiGetResultString(status, &message);
  std::fprintf(stderr, "%s: %s\n", operation, message ? message : "CUPTI error");
  std::exit(EXIT_FAILURE);
}

class Activity {
  struct Timestamp {
    uint64_t start;
    uint64_t end;
  };
  inline static std::mutex mutex;
  inline static std::vector<Timestamp> timestamps;

  static void CUPTIAPI request(uint8_t **buffer, size_t *size, size_t *max_records) {
    *size = 32 * 1024;
    *buffer = static_cast<uint8_t *>(std::malloc(*size));
    if (!*buffer) {
      std::fprintf(stderr, "Cannot allocate CUPTI activity buffer\n");
      std::exit(EXIT_FAILURE);
    }
    *max_records = 0;
  }

  static void CUPTIAPI complete(CUcontext context, uint32_t stream, uint8_t *buffer,
                               size_t, size_t valid_size) {
    std::lock_guard<std::mutex> lock(mutex);
    if (valid_size) {
      CUpti_Activity *record = nullptr;
      for (;;) {
        auto status = cuptiActivityGetNextRecord(buffer, valid_size, &record);
        if (status == CUPTI_ERROR_MAX_LIMIT_REACHED)
          break;
        check_activity(status, "read CUPTI activity record");
        if (record->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) {
          // Kernel9 is CUDA 12.4's record. Later versions append fields after
          // these timestamps. Read the common fields without aliasing the record.
          const auto *bytes = reinterpret_cast<const uint8_t *>(record);
          Timestamp time;
          std::memcpy(&time.start, bytes + offsetof(CUpti_ActivityKernel9, start), sizeof(time.start));
          std::memcpy(&time.end, bytes + offsetof(CUpti_ActivityKernel9, end), sizeof(time.end));
          timestamps.push_back(time);
        }
      }
    }
    size_t dropped = 0;
    check_activity(cuptiActivityGetNumDroppedRecords(context, stream, &dropped),
                   "query dropped activity records");
    if (dropped) {
      std::fprintf(stderr, "CUPTI dropped %zu activity records\n", dropped);
      std::exit(EXIT_FAILURE);
    }
    std::free(buffer);
  }

 public:
  void start() {
    check_activity(cuptiActivityRegisterCallbacks(request, complete), "register CUPTI activity callbacks");
    check_activity(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL), "enable CUPTI kernel activity");
  }

  void finish() {
    check_activity(cuptiActivityFlushAll(0), "flush CUPTI kernel activity");
    check_activity(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL), "disable CUPTI kernel activity");
    std::lock_guard<std::mutex> lock(mutex);
    if (timestamps.size() != samples) {
      std::fprintf(stderr, "Expected %u kernel activity records, got %zu\n", samples, timestamps.size());
      std::exit(EXIT_FAILURE);
    }
    std::sort(timestamps.begin(), timestamps.end(),
              [](const Timestamp &a, const Timestamp &b) { return a.start < b.start; });
    std::puts("sample,cupti_kernel_duration_ns");
    for (unsigned i = 0; i < samples; ++i) {
      const auto &time = timestamps[i];
      if (!time.start || time.end <= time.start) {
        std::fprintf(stderr, "Invalid CUPTI kernel timestamps for sample %u\n", i);
        std::exit(EXIT_FAILURE);
      }
      std::printf("%u,%llu\n", i, static_cast<unsigned long long>(time.end - time.start));
    }
  }
};

struct Clocks {
  uint64_t start;
  uint64_t end;
};

// Each benchmark launches one CTA, so every thread's timestamps share a clock.
inline void print_clocks(unsigned sample, const std::vector<Clocks> &clocks) {
  uint64_t first = clocks.front().start;
  uint64_t last = 0;
  for (const auto &thread : clocks) {
    if (thread.end <= thread.start) {
      std::fprintf(stderr, "Invalid SM clock timestamps for sample %u\n", sample);
      std::exit(EXIT_FAILURE);
    }
    first = std::min(first, thread.start);
    last = std::max(last, thread.end);
  }
  std::printf("%u,%llu\n", sample, static_cast<unsigned long long>(last - first));
}

template <typename Launch, typename ReadClocks>
void measure(bool cycles, Launch launch_and_wait, ReadClocks read_clocks) {
  for (unsigned i = 0; i < warmups; ++i)
    launch_and_wait();
  if (cycles) {
    std::puts("sample,sm_clock64_span_cycles");
    for (unsigned i = 0; i < samples; ++i) {
      launch_and_wait();
      print_clocks(i, read_clocks());
    }
  } else {
    Activity activity;
    activity.start();
    for (unsigned i = 0; i < samples; ++i)
      launch_and_wait();
    activity.finish();
  }
}
} // namespace collector
