#include <cuda_runtime.h>

#define FFMA4 \
  "fma.rn.f32 %0, %4, %5, %0;\n\t" \
  "fma.rn.f32 %1, %4, %5, %1;\n\t" \
  "fma.rn.f32 %2, %4, %5, %2;\n\t" \
  "fma.rn.f32 %3, %4, %5, %3;\n\t"
#define FFMA16 FFMA4 FFMA4 FFMA4 FFMA4
#define FFMA64 FFMA16 FFMA16 FFMA16 FFMA16

extern "C" __global__ void collector_ffma(const float4 *input,
                                          float4 *output, unsigned repeats) {
  const unsigned lane = threadIdx.x;
  const float4 values = input[lane];
  float a = 0, b = 0, c = 0, d = 0;

  // PTX keeps the instruction and dependency pattern explicit. The build
  // checks physical operands in SASS and creates the matched cubin pair.
  asm volatile(
      "{ .reg .u32 i; .reg .pred again;\n\t"
      "mov.u32 i, %7;\n\t"
      "FFMA_LOOP:\n\t"
      FFMA64
      "sub.u32 i, i, 1;\n\t"
      "setp.ne.u32 again, i, 0;\n\t"
      "@again bra FFMA_LOOP;\n\t"
      "add.rn.f32 %0, %0, %6;\n\t"
      "add.rn.f32 %1, %1, %8;\n\t"
      "}\n"
      : "+f"(a), "+f"(b), "+f"(c), "+f"(d)
      : "f"(values.x), "f"(values.y), "f"(values.z), "r"(repeats), "f"(values.w));
  output[lane] = make_float4(a, b, c, d);
}
