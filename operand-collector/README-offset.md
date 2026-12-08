# FFMA register-offset experiment

This separate experiment preserves the earlier matrix and parity runs. It runs
only FFMA kernels with identical code, resource metadata, inputs and four
accumulator dependencies, changing the two source register numbers:

| Layout | Source offsets from each accumulator | Modeled banks, sub-core on | Modeled banks, sub-core off |
|---|---|---|---|
| `o1` | -1, +1 | three distinct | three distinct |
| `o16` | -16, -32 | one bank | three distinct |
| `o64` | -64, -128 | one bank | one bank |

The table applies to the detailed model with 64 banks per SM and 16 per
sub-core. It is not a claim about physical Hopper register banks. The simple
collector does not model detailed bank arbitration. Source registers are
distinct; all contain 1.0, and all reuse flags are cleared. The generator
builds the same cubin template for each layout and verifies the 64 final SASS
instructions, register offsets, operand liveness and reuse flags. It fails
rather than silently using a different allocation. The driver checks every
output. Each case uses one 128-thread CTA and 64 FFMAs per loop iteration.

The template keeps 192 loaded values live across the loop to reserve enough
registers for the offsets. It reads them into a checked checksum before the
loop, so the rewritten operands have completed their loads. On the local CUDA 13.4 compiler it uses 254
registers per thread without spills; the exact compiler result is recorded in
`ffma-offset-build.log`. The setup and teardown perform many memory operations,
so these kernels are not directly comparable in runtime with the older parity
kernels. Resource use, launch geometry and setup stay matched across offsets.

## Capture

From the experiments repository root, load CUDA with `ptxas` and `cuobjdump`,
and build the NVBit tracer and trace postprocessor. Adjust Slurm GPU options
for the cluster:

```bash
sbatch --gres=gpu:h100:1 operand-collector/run-offset.sbatch H100
sbatch --gres=gpu:h200:1 operand-collector/run-offset.sbatch H200
```

Set `FFMA_REPEATS='256 1024 4096'` to change the default iteration counts.
Each job takes 30 uninstrumented hardware timings per case, then captures one
trace. Output goes to `operand-collector/runs/offset-<job-id>-<device>/` and
never overwrites an existing run. Copy the complete directory back to the host.
The script does not run matrix multiplication or change prior captures.

## Replay and plots

Build Accel-Sim and load its runtime environment on the host. The replay uses
the 64-bank baseline with detailed/simple and sub-core off/on, checks dynamic
instruction counts across the three offsets, and stores raw cycles as well as
runtime estimates and signed error against the hardware median.

```bash
bash operand-collector/replay-offset.sh operand-collector/runs/offset-JOB-H100
bash operand-collector/replay-offset.sh operand-collector/runs/offset-JOB-H200
python3 operand-collector/plot-offset.py \
  operand-collector/runs/offset-JOB-H100/replay \
  operand-collector/runs/offset-JOB-H200/replay --output offset-plots
```

`plot-offset.py` requires Matplotlib and writes runtime, signed error and
simulator-cycle figures. The default simulator core clock is
used to convert cycles to runtime. Hardware timings are CUDA event durations,
not hardware cycle counts; measure or control the GPU clock separately when
interpreting runtime error. Compare the same repeat count across offsets.
