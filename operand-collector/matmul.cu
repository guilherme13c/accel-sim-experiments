#include <cuda_runtime.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "collector-measure.h"

namespace {
constexpr int tile = 32;
constexpr int block_x = 8;
constexpr int block_y = 16;
constexpr int threads = block_x * block_y;
constexpr int row_outputs = tile / block_y;
constexpr int col_outputs = tile / block_x;
constexpr int max_dimension = 16384;

void check(cudaError_t status, const char *operation) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
    std::exit(EXIT_FAILURE);
  }
}

int parse_dimension(const char *text) {
  char *end = nullptr;
  errno = 0;
  const long value = std::strtol(text, &end, 10);
  if (errno || end == text || *end || value < tile || value > max_dimension ||
      value % tile != 0) {
    return 0;
  }
  return static_cast<int>(value);
}

// Small, exactly representable inputs keep every FP32 partial sum exact.
float input_value(unsigned index, unsigned seed) {
  unsigned bits = (index ^ seed) * 0x9e3779b1u;
  bits ^= bits >> 16;
  bits *= 0x85ebca6bu;
  return static_cast<float>(static_cast<int>(bits >> 29) - 4);
}

__device__ __forceinline__ void matmul_body(const float *__restrict__ a, const float *__restrict__ b,
                                          float *__restrict__ c, int n) {
  __shared__ float a_tile[tile][tile + 1];
  __shared__ float b_tile[tile][tile];
  const int tid = threadIdx.y * block_x + threadIdx.x;
  // Every thread visits the same tiles, so all barriers remain block-wide.
  for (int block_row = 0; block_row < n; block_row += tile) {
    for (int block_col = 0; block_col < n; block_col += tile) {
      float sum[row_outputs][col_outputs] = {};

      for (int base = 0; base < n; base += tile) {
#pragma unroll
        for (int offset = 0; offset < tile * tile; offset += threads) {
          const int index = offset + tid;
          const int row = index / tile;
          const int col = index % tile;
          a_tile[row][col] = a[(block_row + row) * n + base + col];
          b_tile[row][col] = b[(base + row) * n + block_col + col];
        }
        __syncthreads();

#pragma unroll
        for (int k = 0; k < tile; ++k) {
          float left[row_outputs];
          float right[col_outputs];
#pragma unroll
          for (int i = 0; i < row_outputs; ++i)
            left[i] = a_tile[threadIdx.y + i * block_y][k];
#pragma unroll
          for (int j = 0; j < col_outputs; ++j)
            right[j] = b_tile[k][threadIdx.x + j * block_x];
#pragma unroll
          for (int i = 0; i < row_outputs; ++i) {
#pragma unroll
            for (int j = 0; j < col_outputs; ++j)
              sum[i][j] = __fmaf_rn(left[i], right[j], sum[i][j]);
          }
        }
        __syncthreads();
      }

#pragma unroll
      for (int i = 0; i < row_outputs; ++i) {
        const int row = block_row + threadIdx.y + i * block_y;
#pragma unroll
        for (int j = 0; j < col_outputs; ++j) {
          const int col = block_col + threadIdx.x + j * block_x;
          c[row * n + col] = sum[i][j];
        }
      }
    }
  }
}

__global__ void collector_matmul(const float *__restrict__ a, const float *__restrict__ b,
                                 float *__restrict__ c, int n) {
  matmul_body(a, b, c, n);
}

__global__ void collector_matmul_clock(const float *__restrict__ a, const float *__restrict__ b,
                                       float *__restrict__ c, int n,
                                       collector::Clocks *__restrict__ clocks) {
  uint64_t start, end;
  asm volatile("mov.u64 %0, %%clock64;" : "=l"(start) :: "memory");
  matmul_body(a, b, c, n);
  asm volatile("mov.u64 %0, %%clock64;" : "=l"(end) :: "memory");
  clocks[threadIdx.y * block_x + threadIdx.x] = {start, end};
}

bool verify(const std::vector<float> &a, const std::vector<float> &b,
            const std::vector<float> &c, int n) {
  // Check every element on small runs. Sample across the entire matrix
  // and include the first and last elements on larger runs.
  const size_t count = c.size();
  const size_t samples = n <= 128 ? count : 256;
  for (size_t sample = 0; sample < samples; ++sample) {
    size_t index = sample;
    if (n > 128) {
      index = sample == 0   ? 0
              : sample == 1 ? count - 1
                            : (sample * 2654435761ULL) % count;
    }
    const int row = index / n;
    const int col = index % n;
    int expected = 0;
    for (int k = 0; k < n; ++k)
      expected += static_cast<int>(a[row * n + k] * b[k * n + col]);
    if (c[index] != expected) {
      std::fprintf(stderr, "C[%d,%d] is %g, expected %d\n", row, col, c[index],
                   expected);
      return false;
    }
  }
  return true;
}
} // namespace

int main(int argc, char **argv) {
  const int n = argc >= 2 ? parse_dimension(argv[1]) : 0;
  const bool trace = argc == 3 && std::strcmp(argv[2], "--trace") == 0;
  const bool cycles = argc == 3 && std::strcmp(argv[2], "--cycles") == 0;
  if (!n || (argc != 2 && !trace && !cycles)) {
    std::fprintf(stderr,
                 "Usage: %s N [--trace|--cycles]\n"
                 "N must be a multiple of %d in [%d, %d].\n",
                 argv[0], tile, tile, max_dimension);
    return EXIT_FAILURE;
  }

  const size_t count = static_cast<size_t>(n) * n;
  const size_t bytes = count * sizeof(float);
  std::vector<float> a(count), b(count), c(count);
  for (size_t i = 0; i < count; ++i) {
    a[i] = input_value(i, 0x243f6a88u);
    b[i] = input_value(i, 0xb7e15162u);
  }

  float *device_a, *device_b, *device_c;
  check(cudaMalloc(&device_a, bytes), "allocate A");
  check(cudaMalloc(&device_b, bytes), "allocate B");
  check(cudaMalloc(&device_c, bytes), "allocate C");
  check(cudaMemcpy(device_a, a.data(), bytes, cudaMemcpyHostToDevice),
        "copy A");
  check(cudaMemcpy(device_b, b.data(), bytes, cudaMemcpyHostToDevice),
        "copy B");

  const dim3 grid(1);
  const dim3 block(block_x, block_y);
  std::vector<collector::Clocks> clocks(cycles ? threads : 0);
  const size_t clock_bytes = clocks.size() * sizeof(collector::Clocks);
  collector::Clocks *device_clocks = nullptr;
  if (cycles)
    check(cudaMalloc(&device_clocks, clock_bytes), "allocate SM timestamps");
  auto launch = [&] {
    if (cycles)
      collector_matmul_clock<<<grid, block>>>(device_a, device_b, device_c, n, device_clocks);
    else
      collector_matmul<<<grid, block>>>(device_a, device_b, device_c, n);
    check(cudaGetLastError(), "launch collector_matmul");
    check(cudaDeviceSynchronize(), "complete matrix launch");
  };

  if (trace) {
    launch();
  } else {
    collector::measure(cycles, launch, [&]() -> const auto & {
      check(cudaMemcpy(clocks.data(), device_clocks, clock_bytes, cudaMemcpyDeviceToHost), "read SM timestamps");
      return clocks;
    });
  }

  if (cycles)
    check(cudaFree(device_clocks), "free SM timestamps");
  check(cudaMemcpy(c.data(), device_c, bytes, cudaMemcpyDeviceToHost),
        "copy C");
  check(cudaFree(device_a), "free A");
  check(cudaFree(device_b), "free B");
  check(cudaFree(device_c), "free C");
  if (!verify(a, b, c, n))
    return EXIT_FAILURE;

  std::fprintf(stderr, "PASS N=%d grid=%ux%u block=%ux%u\n", n, grid.x, grid.y,
               block.x, block.y);
}
