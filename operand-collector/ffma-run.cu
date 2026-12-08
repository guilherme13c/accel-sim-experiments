#include <cuda.h>
#include <vector_types.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
constexpr unsigned threads = 128;

void check(CUresult status, const char *operation) {
  if (status != CUDA_SUCCESS) {
    const char *message = nullptr;
    cuGetErrorString(status, &message);
    std::fprintf(stderr, "%s: %s\n", operation, message ? message : "CUDA error");
    std::exit(EXIT_FAILURE);
  }
}
} // namespace

int main(int argc, char **argv) {
  char *end = nullptr;
  errno = 0;
  const long count = argc >= 3 ? std::strtol(argv[2], &end, 10) : 0;
  const bool trace = argc == 4 && std::strcmp(argv[3], "--trace") == 0;
  if (errno || count < 1 || count > 16384 || *end || (argc != 3 && !trace)) {
    std::fprintf(stderr, "Usage: %s MODULE.cubin REPEATS [--trace]\n", argv[0]);
    return EXIT_FAILURE;
  }
  unsigned repeats = count;
  std::vector<float4> input(threads), output(threads);
  for (unsigned lane = 0; lane < threads; ++lane) {
    const float x = 1 + lane % 4;
    const float y = 1 + lane % 2;
    input[lane] = {x, y, y, x};
  }

  check(cuInit(0), "initialize CUDA");
  CUdevice device;
  CUcontext context;
  check(cuDeviceGet(&device, 0), "get CUDA device");
  check(cuDevicePrimaryCtxRetain(&context, device), "retain primary context");
  check(cuCtxSetCurrent(context), "set CUDA context");
  CUmodule module;
  CUfunction kernel;
  check(cuModuleLoad(&module, argv[1]), "load FFMA cubin");
  check(cuModuleGetFunction(&kernel, module, "collector_ffma"), "find FFMA kernel");

  constexpr size_t bytes = threads * sizeof(float4);
  CUdeviceptr in, out;
  check(cuMemAlloc(&in, bytes), "allocate inputs");
  check(cuMemAlloc(&out, bytes), "allocate outputs");
  check(cuMemcpyHtoD(in, input.data(), bytes), "copy inputs");

  void *params[] = {&in, &out, &repeats};
  auto launch = [&] {
    check(cuLaunchKernel(kernel, 1, 1, 1, threads, 1, 1, 0, nullptr, params, nullptr),
          "launch collector_ffma");
  };

  std::vector<float> timings;
  if (trace) {
    launch();
    check(cuCtxSynchronize(), "complete trace launch");
  } else {
    for (int warmup = 0; warmup < 5; ++warmup)
      launch();
    check(cuCtxSynchronize(), "complete warmup");
    CUevent start, stop;
    check(cuEventCreate(&start, CU_EVENT_DEFAULT), "create start event");
    check(cuEventCreate(&stop, CU_EVENT_DEFAULT), "create stop event");
    for (int sample = 0; sample < 30; ++sample) {
      check(cuEventRecord(start, nullptr), "record start");
      launch();
      check(cuEventRecord(stop, nullptr), "record stop");
      check(cuEventSynchronize(stop), "complete timed launch");
      float milliseconds;
      check(cuEventElapsedTime(&milliseconds, start, stop), "read elapsed time");
      timings.push_back(milliseconds * 1000.0f);
    }
    check(cuEventDestroy(start), "destroy start event");
    check(cuEventDestroy(stop), "destroy stop event");
  }

  check(cuMemcpyDtoH(output.data(), out, bytes), "copy outputs");
  check(cuMemFree(in), "free inputs");
  check(cuMemFree(out), "free outputs");
  check(cuModuleUnload(module), "unload FFMA cubin");
  check(cuDevicePrimaryCtxRelease(device), "release CUDA context");
  for (unsigned lane = 0; lane < threads; ++lane) {
    const auto &v = input[lane];
    const auto &got = output[lane];
    const float sum = 16 * repeats * v.x * v.y;
    if (got.x != sum + v.z || got.y != sum + v.w || got.z != sum || got.w != sum) {
      std::fprintf(stderr, "FFMA result mismatch at lane %u\n", lane);
      return EXIT_FAILURE;
    }
  }
  if (!trace) {
    std::puts("repeats,sample,time_us");
    for (size_t sample = 0; sample < timings.size(); ++sample)
      std::printf("%u,%zu,%.6f\n", repeats, sample, timings[sample]);
  }
}
