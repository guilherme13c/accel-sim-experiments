#include <cuda.h>
#include <vector_types.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "collector-measure.h"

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
  const bool cycles = argc == 4 && std::strcmp(argv[3], "--cycles") == 0;
  if (errno || count < 1 || count > 16384 || *end || (argc != 3 && !trace && !cycles)) {
    std::fprintf(stderr, "Usage: %s MODULE.cubin REPEATS [--trace|--cycles]\n", argv[0]);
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
  check(cuModuleGetFunction(&kernel, module, cycles ? "collector_ffma_clock" : "collector_ffma"),
        "find FFMA kernel");

  constexpr size_t bytes = threads * values_per_thread * sizeof(float);
  CUdeviceptr in, out;
  check(cuMemAlloc(&in, bytes), "allocate inputs");
  check(cuMemAlloc(&out, bytes), "allocate outputs");
  check(cuMemcpyHtoD(in, input.data(), bytes), "copy inputs");

  std::vector<collector::Clocks> clocks(cycles ? threads : 0);
  const size_t clock_bytes = clocks.size() * sizeof(collector::Clocks);
  CUdeviceptr device_clocks = 0;
  if (cycles)
    check(cuMemAlloc(&device_clocks, clock_bytes), "allocate SM timestamps");
  void *params[] = {&in, &out, &repeats, &device_clocks};
  auto launch = [&] {
    check(cuLaunchKernel(kernel, 1, 1, 1, threads, 1, 1, 0, nullptr, params, nullptr),
          "launch collector_ffma");
    check(cuCtxSynchronize(), "complete FFMA launch");
  };
  if (trace) {
    launch();
  } else {
    collector::measure(cycles, launch, [&]() -> const auto & {
      check(cuMemcpyDtoH(clocks.data(), device_clocks, clock_bytes), "read SM timestamps");
      return clocks;
    });
  }

  if (cycles)
    check(cuMemFree(device_clocks), "free SM timestamps");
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
