#include <cuda.h>
#include <vector_types.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "cupti-profile.h"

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
  constexpr size_t values_per_thread = 193;
  std::vector<float> input(threads * values_per_thread, 1.0f);
  std::vector<float> output(threads * values_per_thread);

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

  constexpr size_t bytes = threads * values_per_thread * sizeof(float);
  CUdeviceptr in, out;
  check(cuMemAlloc(&in, bytes), "allocate inputs");
  check(cuMemAlloc(&out, bytes), "allocate outputs");
  check(cuMemcpyHtoD(in, input.data(), bytes), "copy inputs");

  void *params[] = {&in, &out, &repeats};
  auto launch = [&] {
    check(cuLaunchKernel(kernel, 1, 1, 1, threads, 1, 1, 0, nullptr, params, nullptr),
          "launch collector_ffma");
  };

  if (!trace) {
    std::fprintf(stderr, "CUPTI: warming up FFMA kernel\n");
    for (int warmup = 0; warmup < 5; ++warmup) launch();
    check(cuCtxSynchronize(), "complete warmup");
    collector_cupti::Profile profile;
    profile.start();
    for (int sample = 0; sample < 30; ++sample) {
      launch();
      check(cuCtxSynchronize(), "complete profiled launch");
    }
    profile.finish();
  } else {
    launch();
    check(cuCtxSynchronize(), "complete trace launch");
  }

  check(cuMemcpyDtoH(output.data(), out, bytes), "copy outputs");
  check(cuMemFree(in), "free inputs");
  check(cuMemFree(out), "free outputs");
  check(cuModuleUnload(module), "unload FFMA cubin");
  check(cuDevicePrimaryCtxRelease(device), "release CUDA context");
  for (unsigned lane = 0; lane < threads; ++lane) {
    for (size_t j = 0; j < values_per_thread; ++j) {
      const float expected = j < 4 ? 16.0f * repeats : (j == 192 ? 192.0f : 1.0f);
      if (output[lane * values_per_thread + j] != expected) {
        std::fprintf(stderr, "FFMA result mismatch at lane %u, slot %zu\n", lane, j);
        return EXIT_FAILURE;
      }
    }
  }
}
