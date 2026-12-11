#pragma once

// Host-side metric configuration and evaluation, using the CUDA 12.4 NVPerf API.
#include <nvperf_host.h>
#include <nvperf_cuda_host.h>
#include <nvperf_target.h>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace collector_metrics {
inline void check(NVPA_Status status, const char *operation) {
  if (status != NVPA_STATUS_SUCCESS) {
    std::fprintf(stderr, "%s: NVPerf error %d\n", operation, static_cast<int>(status));
    std::exit(EXIT_FAILURE);
  }
}

class Evaluator {
  std::vector<uint8_t> scratch;
 public:
  NVPW_MetricsEvaluator *handle;
  Evaluator(const std::string &chip, const uint8_t *availability) {
    NVPW_CUDA_MetricsEvaluator_CalculateScratchBufferSize_Params size = {NVPW_CUDA_MetricsEvaluator_CalculateScratchBufferSize_Params_STRUCT_SIZE};
    size.pChipName = chip.c_str();
    size.pCounterAvailabilityImage = availability;
    check(NVPW_CUDA_MetricsEvaluator_CalculateScratchBufferSize(&size), "metric evaluator size");
    scratch.resize(size.scratchBufferSize);
    NVPW_CUDA_MetricsEvaluator_Initialize_Params init = {NVPW_CUDA_MetricsEvaluator_Initialize_Params_STRUCT_SIZE};
    init.pChipName = chip.c_str(); init.pCounterAvailabilityImage = availability;
    init.pScratchBuffer = scratch.data(); init.scratchBufferSize = scratch.size();
    check(NVPW_CUDA_MetricsEvaluator_Initialize(&init), "initialize metric evaluator");
    handle = init.pMetricsEvaluator;
  }
  ~Evaluator() {
    NVPW_MetricsEvaluator_Destroy_Params params = {NVPW_MetricsEvaluator_Destroy_Params_STRUCT_SIZE};
    params.pMetricsEvaluator = handle;
    check(NVPW_MetricsEvaluator_Destroy(&params), "destroy metric evaluator");
  }
  NVPW_MetricEvalRequest request(const std::string &metric) {
    NVPW_MetricEvalRequest result = {};
    NVPW_MetricsEvaluator_ConvertMetricNameToMetricEvalRequest_Params convert = {NVPW_MetricsEvaluator_ConvertMetricNameToMetricEvalRequest_Params_STRUCT_SIZE};
    convert.pMetricsEvaluator = handle; convert.pMetricName = metric.c_str();
    convert.pMetricEvalRequest = &result; convert.metricEvalRequestStructSize = NVPW_MetricEvalRequest_STRUCT_SIZE;
    check(NVPW_MetricsEvaluator_ConvertMetricNameToMetricEvalRequest(&convert), "resolve metric");
    return result;
  }
};

inline void configure(const std::string &chip, const std::vector<std::string> &metrics,
                      const uint8_t *availability, std::vector<uint8_t> &config,
                      std::vector<uint8_t> &prefix) {
  std::fprintf(stderr, "CUPTI: creating metric evaluator\n");
  Evaluator eval(chip, availability);
  std::vector<std::string> names;
  for (const auto &metric : metrics) {
    std::fprintf(stderr, "CUPTI: resolving %s\n", metric.c_str());
    auto req = eval.request(metric);
    NVPW_MetricsEvaluator_GetMetricRawDependencies_Params deps = {NVPW_MetricsEvaluator_GetMetricRawDependencies_Params_STRUCT_SIZE};
    deps.pMetricsEvaluator = eval.handle; deps.pMetricEvalRequests = &req;
    deps.numMetricEvalRequests = 1; deps.metricEvalRequestStructSize = NVPW_MetricEvalRequest_STRUCT_SIZE;
    deps.metricEvalRequestStrideSize = sizeof(req);
    check(NVPW_MetricsEvaluator_GetMetricRawDependencies(&deps), "count raw metric dependencies");
    std::vector<const char *> pointers(deps.numRawDependencies);
    deps.ppRawDependencies = pointers.data();
    check(NVPW_MetricsEvaluator_GetMetricRawDependencies(&deps), "get raw metric dependencies");
    for (const auto *name : pointers) names.emplace_back(name);
  }
  std::vector<NVPA_RawMetricRequest> raw;
  for (const auto &name : names) {
    NVPA_RawMetricRequest req = {NVPA_RAW_METRIC_REQUEST_STRUCT_SIZE};
    req.pMetricName = name.c_str(); req.isolated = true; req.keepInstances = true;
    raw.push_back(req);
  }
  std::fprintf(stderr, "CUPTI: creating raw metrics configuration\n");
  NVPW_CUDA_RawMetricsConfig_Create_V2_Params create = {NVPW_CUDA_RawMetricsConfig_Create_V2_Params_STRUCT_SIZE};
  create.activityKind = NVPA_ACTIVITY_KIND_PROFILER; create.pChipName = chip.c_str();
  create.pCounterAvailabilityImage = availability;
  check(NVPW_CUDA_RawMetricsConfig_Create_V2(&create), "create metric configuration");
  NVPW_RawMetricsConfig_BeginPassGroup_Params begin = {NVPW_RawMetricsConfig_BeginPassGroup_Params_STRUCT_SIZE};
  begin.pRawMetricsConfig = create.pRawMetricsConfig;
  check(NVPW_RawMetricsConfig_BeginPassGroup(&begin), "begin metric pass group");
  NVPW_RawMetricsConfig_AddMetrics_Params add = {NVPW_RawMetricsConfig_AddMetrics_Params_STRUCT_SIZE};
  add.pRawMetricsConfig = create.pRawMetricsConfig; add.pRawMetricRequests = raw.data(); add.numMetricRequests = raw.size();
  check(NVPW_RawMetricsConfig_AddMetrics(&add), "add raw metrics");
  NVPW_RawMetricsConfig_EndPassGroup_Params end = {NVPW_RawMetricsConfig_EndPassGroup_Params_STRUCT_SIZE};
  end.pRawMetricsConfig = create.pRawMetricsConfig;
  check(NVPW_RawMetricsConfig_EndPassGroup(&end), "end metric pass group");
  NVPW_RawMetricsConfig_GenerateConfigImage_Params generate = {NVPW_RawMetricsConfig_GenerateConfigImage_Params_STRUCT_SIZE};
  generate.pRawMetricsConfig = create.pRawMetricsConfig;
  check(NVPW_RawMetricsConfig_GenerateConfigImage(&generate), "generate metric configuration");
  NVPW_RawMetricsConfig_GetConfigImage_Params get = {NVPW_RawMetricsConfig_GetConfigImage_Params_STRUCT_SIZE};
  get.pRawMetricsConfig = create.pRawMetricsConfig;
  check(NVPW_RawMetricsConfig_GetConfigImage(&get), "get configuration size");
  config.resize(get.bytesCopied); get.bytesAllocated = config.size(); get.pBuffer = config.data();
  check(NVPW_RawMetricsConfig_GetConfigImage(&get), "get configuration image");
  NVPW_RawMetricsConfig_Destroy_Params destroy = {NVPW_RawMetricsConfig_Destroy_Params_STRUCT_SIZE};
  destroy.pRawMetricsConfig = create.pRawMetricsConfig;
  check(NVPW_RawMetricsConfig_Destroy(&destroy), "destroy metric configuration");

  std::fprintf(stderr, "CUPTI: creating counter data prefix\n");
  NVPW_CUDA_CounterDataBuilder_Create_Params builder = {NVPW_CUDA_CounterDataBuilder_Create_Params_STRUCT_SIZE};
  builder.pChipName = chip.c_str(); builder.pCounterAvailabilityImage = availability;
  check(NVPW_CUDA_CounterDataBuilder_Create(&builder), "create counter data builder");
  NVPW_CounterDataBuilder_AddMetrics_Params add_data = {NVPW_CounterDataBuilder_AddMetrics_Params_STRUCT_SIZE};
  add_data.pCounterDataBuilder = builder.pCounterDataBuilder; add_data.pRawMetricRequests = raw.data(); add_data.numMetricRequests = raw.size();
  check(NVPW_CounterDataBuilder_AddMetrics(&add_data), "add counter data metrics");
  NVPW_CounterDataBuilder_GetCounterDataPrefix_Params get_prefix = {NVPW_CounterDataBuilder_GetCounterDataPrefix_Params_STRUCT_SIZE};
  get_prefix.pCounterDataBuilder = builder.pCounterDataBuilder;
  check(NVPW_CounterDataBuilder_GetCounterDataPrefix(&get_prefix), "get counter prefix size");
  prefix.resize(get_prefix.bytesCopied); get_prefix.bytesAllocated = prefix.size(); get_prefix.pBuffer = prefix.data();
  check(NVPW_CounterDataBuilder_GetCounterDataPrefix(&get_prefix), "get counter prefix");
  NVPW_CounterDataBuilder_Destroy_Params destroy_builder = {NVPW_CounterDataBuilder_Destroy_Params_STRUCT_SIZE};
  destroy_builder.pCounterDataBuilder = builder.pCounterDataBuilder;
  check(NVPW_CounterDataBuilder_Destroy(&destroy_builder), "destroy counter data builder");
}

struct Value { std::vector<std::pair<std::string, double>> ranges; };
inline std::vector<Value> evaluate(const std::string &chip, const uint8_t *availability,
                                   const std::vector<uint8_t> &data, const std::vector<std::string> &metrics) {
  Evaluator eval(chip, availability);
  NVPW_CounterData_GetNumRanges_Params count = {NVPW_CounterData_GetNumRanges_Params_STRUCT_SIZE};
  count.pCounterDataImage = data.data();
  check(NVPW_CounterData_GetNumRanges(&count), "count profiled ranges");
  NVPW_MetricsEvaluator_SetDeviceAttributes_Params attributes = {NVPW_MetricsEvaluator_SetDeviceAttributes_Params_STRUCT_SIZE};
  attributes.pMetricsEvaluator = eval.handle; attributes.pCounterDataImage = data.data(); attributes.counterDataImageSize = data.size();
  check(NVPW_MetricsEvaluator_SetDeviceAttributes(&attributes), "set metric device attributes");
  std::vector<Value> values(metrics.size());
  for (size_t i = 0; i < metrics.size(); ++i) {
    auto req = eval.request(metrics[i]);
    for (size_t range = 0; range < count.numRanges; ++range) {
      NVPW_Profiler_CounterData_GetRangeDescriptions_Params desc = {NVPW_Profiler_CounterData_GetRangeDescriptions_Params_STRUCT_SIZE};
      desc.pCounterDataImage = data.data(); desc.rangeIndex = range;
      check(NVPW_Profiler_CounterData_GetRangeDescriptions(&desc), "count range names");
      std::vector<const char *> parts(desc.numDescriptions);
      desc.ppDescriptions = parts.data();
      check(NVPW_Profiler_CounterData_GetRangeDescriptions(&desc), "get range names");
      std::string name;
      for (auto part : parts) { if (!name.empty()) name += '/'; name += part; }
      double value = 0;
      NVPW_MetricsEvaluator_EvaluateToGpuValues_Params query = {NVPW_MetricsEvaluator_EvaluateToGpuValues_Params_STRUCT_SIZE};
      query.pMetricsEvaluator = eval.handle; query.pMetricEvalRequests = &req; query.numMetricEvalRequests = 1;
      query.metricEvalRequestStructSize = NVPW_MetricEvalRequest_STRUCT_SIZE; query.metricEvalRequestStrideSize = sizeof(req);
      query.pCounterDataImage = data.data(); query.counterDataImageSize = data.size(); query.rangeIndex = range;
      query.isolated = true; query.pMetricValues = &value;
      check(NVPW_MetricsEvaluator_EvaluateToGpuValues(&query), "evaluate metric");
      values[i].ranges.emplace_back(name, value);
    }
  }
  return values;
}
} // namespace collector_metrics
