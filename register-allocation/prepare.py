#!/usr/bin/env python3
"""Prepare a pinned CUTLASS example with one consumer allocation changed."""
import argparse
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('cutlass', type=Path)
p.add_argument('output', type=Path)
p.add_argument('registers', type=int)
a = p.parse_args()
if a.registers < 24 or a.registers > 256 or a.registers % 8:
    p.error('consumer register count must be a multiple of 8 in [24, 256]')

def replace_once(text, old, new):
    if text.count(old) != 1:
        raise SystemExit(f'Expected exactly one occurrence of {old!r}')
    return text.replace(old, new)

header = a.cutlass / 'include/cutlass/gemm/kernel/sm90_gemm_tma_warpspecialized_pingpong.hpp'
source = a.cutlass / 'examples/48_hopper_warp_specialized_gemm/48_hopper_warp_specialized_gemm.cu'
overlay = a.output / 'include/cutlass/gemm/kernel'
overlay.mkdir(parents=True, exist_ok=True)
text = header.read_text()
text = replace_once(text, 'MmaRegisterRequirement = 232;', f'MmaRegisterRequirement = {a.registers};')
(overlay / header.name).write_text(text)
text = source.read_text()
text = replace_once(text, '#include "cutlass/cutlass.h"', '#include "collector-measure.h"\n#include "cutlass/cutlass.h"')
text = replace_once(text, '    cutlass::epilogue::collective::EpilogueScheduleAuto\n  >::CollectiveOp;',
                    '    cutlass::epilogue::TmaWarpSpecialized\n  >::CollectiveOp;')
text = replace_once(text, '    cutlass::gemm::collective::KernelScheduleAuto\n  >::CollectiveOp;',
                    '    cutlass::gemm::KernelTmaWarpSpecializedPingpong\n  >::CollectiveOp;')
text = replace_once(text, '  // Correctness / Warmup iteration\n  CUTLASS_CHECK(gemm.run());',
                    '''  // Check the host-side shape and report errors at the failing launch.
  std::cerr << "GEMM M=" << options.m << " N=" << options.n << " K=" << options.k << std::endl;
  std::cerr << "GEMM argument K=" << cute::get<2>(arguments.problem_shape) << std::endl;
  if (options.m != 16384 || options.n != 16384 || options.k != 16384 ||
      cute::get<2>(arguments.problem_shape) != 16384) {
    std::cerr << "Unexpected problem shape" << std::endl;
    return 1;
  }
  CUTLASS_CHECK(gemm.run());
  CUDA_CHECK(cudaDeviceSynchronize());''')
start = text.index('  // Run profiling loop\n')
end = text.index('\n  return 0;\n}', start)
text = text[:start] + '''  auto launch = [&]() {
    CUTLASS_CHECK(gemm.run());
    CUDA_CHECK(cudaDeviceSynchronize());
  };
  for (unsigned i = 0; i < collector::warmups; ++i) launch();
  collector::Activity activity;
  activity.start();
  for (unsigned i = 0; i < collector::samples; ++i) launch();
  activity.finish();
''' + text[end:]
(a.output / 'gemm.cu').write_text(text)
