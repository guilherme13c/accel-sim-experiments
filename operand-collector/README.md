# Operand collector experiment

## Capture on Slurm

From the experiments repository root, load CUDA and build the Accel-Sim NVBit
tracer and its trace postprocessor. Submit one job per GPU type. Adjust the GPU
resource and partition options for your cluster.

```bash
sbatch --gres=gpu:h100:1 operand-collector/run.sbatch H100
sbatch --gres=gpu:h200:1 operand-collector/run.sbatch H200
```

Append matrix dimensions after the device argument to override the default
`32 64 128 192 256` sweep. Set `FFMA_REPEATS` to a space-separated list to
override the default `256 1024 4096` loop iterations. Both workloads use one
block of 128 threads. The FFMA generator verifies the Hopper register operands
and reuse flags in both cubins before the benchmark runs.

Each job saves 30 uninstrumented timing samples per case and captures a single
matching kernel launch with NVBit. Copy the full
`operand-collector/runs/<job-id>-<device>/` directory to the host after the
job finishes. A complete capture contains `device.txt` and `cases.tsv`.
The processed trace lists use paths relative to their trace directory.

## Replay on the host

Build Accel-Sim on the host and load its runtime environment. Run the following
from the experiments repository root, pointing at the copied directories.

```bash
bash operand-collector/replay.sh /path/to/123-H100
bash operand-collector/replay.sh /path/to/456-H200
```

Set `ACCEL_SIM_ROOT` if the checkout is elsewhere. The replay script selects
the device's configuration from the host checkout. It runs both collectors
with sub-core mode on and off, and repeats the detailed runs with 16 register
banks. By default it saves configs, logs, and the two result CSVs under
`replay/` inside the capture directory. Pass a new output directory as the
second argument for a rerun.

## Plot the results

Use a Python environment with Matplotlib installed.

```bash
python3 operand-collector/plot.py /path/to/123-H100/replay /path/to/456-H200/replay --output plots
```

One or both devices can be plotted. Each device gets a runtime figure and a
signed percentage error figure in PNG and PDF, with panels for matrix multiply
and the two FFMA layouts. Error is relative to the median hardware runtime.
Compare the same- and mixed-parity FFMA cases at a fixed repeat count and
simulator configuration. The parity labels describe the register layouts.
Whether they produce a timing penalty on Hopper is the outcome of the experiment.
