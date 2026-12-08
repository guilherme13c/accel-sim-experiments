#!/bin/bash
#SBATCH --job-name=operand-collector
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --time=00:10:00
#SBATCH --output=collector-%j.log

# Submit from the experiments repository root, using the site's GPU options:
# sbatch --gres=gpu:h100:1 operand-collector/run.sbatch H100 32 64 128 192 256
# sbatch --gres=gpu:h200:1 operand-collector/run.sbatch H200 32 64 128 192 256
# Build the NVBit tracer and load the CUDA environment on the cluster.
# FFMA_REPEATS sets the space-separated repeat counts for the FFMA family.
# Compare "same" and "mixed" at the same repeat count, collector and bank count.
# The same-parity layout is a Hopper hypothesis based on the Turing experiment.
set -euo pipefail
export LC_ALL=C

fail() {
  printf '%s\n' "$*" >&2; exit 1
}

device=${1:-}
[[ $device == H100 || $device == H200 ]] || fail "Usage: sbatch operand-collector/run.sbatch H100|H200 [N ...]"
shift
(($#)) || set -- 32 64 128 192 256
sizes=("$@")
read -r -a ffma_repeats <<<"${FFMA_REPEATS:-256 1024 4096}"
((${#ffma_repeats[@]})) || fail "FFMA_REPEATS must contain at least one repeat count"
declare -A seen_repeats=()
for repeats in "${ffma_repeats[@]}"; do
  [[ $repeats =~ ^[1-9][0-9]{0,4}$ ]] && ((repeats <= 16384)) ||
    fail "Invalid FFMA repeat count: $repeats"
  [[ ! -v seen_repeats[$repeats] ]] || fail "Duplicate FFMA repeat count: $repeats"
  seen_repeats[$repeats]=1
done
declare -A seen=()
for n in "${sizes[@]}"; do
  [[ $n =~ ^[1-9][0-9]{0,4}$ ]] && ((n <= 16384 && n % 32 == 0)) ||
    fail "Invalid matrix size: $n (expected a multiple of 32 up to 16384)"
  [[ ! -v seen[$n] ]] || fail "Duplicate matrix size: $n"
  seen[$n]=1
done

experiments=${SLURM_SUBMIT_DIR:-$PWD}
benchmark_dir=$experiments/operand-collector
source_file=$benchmark_dir/matmul.cu
repo=$(cd "${ACCEL_SIM_ROOT:-$experiments/..}" && pwd)
tracer=$repo/util/tracer_nvbit/tracer_tool
postprocess=$tracer/traces-processing/post-traces-processing
[[ -f $source_file && -f $tracer/tracer_tool.so && -x $postprocess ]] ||
  fail "Submit from experiments and build NVBit first."

gpu_id=${SLURM_JOB_GPUS:-${CUDA_VISIBLE_DEVICES:-}}
[[ -n $gpu_id && $gpu_id != *,* ]] || fail "Expected one allocated GPU"
gpu=$(nvidia-smi -i "$gpu_id" --query-gpu=name,uuid,driver_version --format=csv,noheader)
[[ $gpu == *"$device"* ]] || fail "Expected $device, allocated GPU is $gpu"

out=$experiments/operand-collector/runs/${SLURM_JOB_ID:?Submit via sbatch}-$device
mkdir -p "$(dirname "$out")"
mkdir "$out"
printf 'Results: %s\n' "$out"
printf '%s\n' "$gpu" >"$out/gpu.txt"
printf '%s\n' "$device" >"$out/device.txt"
nvcc --version >"$out/cuda.txt"
git -C "$repo" rev-parse HEAD >"$out/accel-sim-revision.txt"
nvidia-smi -i "$gpu_id" -q >"$out/gpu-before.txt"
nvcc -arch=sm_90a -O3 -lineinfo -Xptxas=-v "$source_file" -o "$out/matmul" >"$out/build.log" 2>&1
cuobjdump --dump-sass "$out/matmul" >"$out/matmul.sass"
nvcc -arch=sm_90a -O3 -cubin -Xptxas=-v "$benchmark_dir/ffma-kernel.cu" \
  -o "$out/ffma-template.cubin" >"$out/ffma-build.log" 2>&1
python3 "$benchmark_dir/make-ffma-pair.py" "$out/ffma-template.cubin" "$out" >"$out/ffma-layouts.log"
cuda_bin=$(dirname "$(readlink -f "$(command -v nvcc)")")
nvcc -O3 "$benchmark_dir/ffma-run.cu" -L"$cuda_bin/../lib64/stubs" -lcuda \
  -o "$out/ffma-run" >>"$out/ffma-build.log" 2>&1
sha256sum "$source_file" "$out/matmul" "$tracer/tracer_tool.so" "$postprocess" \
  "$benchmark_dir/ffma-kernel.cu" "$benchmark_dir/make-ffma-pair.py" "$benchmark_dir/ffma-run.cu" \
  "$out/ffma-run" "$out/ffma-mixed.cubin" "$out/ffma-same.cubin" >"$out/sha256.txt"

printf 'family\twork\tlayout\tcase\n' >"$out/cases.partial.tsv"

capture_case() {
  local family=$1 work=$2 layout=$3 case_name=$4
  shift 4
  local case_dir=$out/$case_name trace_file
  mkdir "$case_dir"
  printf 'Measuring and tracing %s %s\n' "$device" "$case_name"
  "$@" >"$case_dir/hardware.csv" 2>"$case_dir/hardware.log"
  (
    cd "$case_dir"
    DYNAMIC_KERNEL_RANGE=1 SPINLOCK_HANDLING_MODE=0 LD_PRELOAD="$tracer/tracer_tool.so${LD_PRELOAD:+:$LD_PRELOAD}" \
      "$@" --trace >trace.log 2>&1
    "$postprocess" traces >postprocess.log 2>&1
  )
  trace_file=$(awk '/^kernel/ { file=$0; count++ } END {
      if (count != 1 || file ~ /\//) exit 1
      print file
    }' "$case_dir/traces/kernelslist.g") || fail "Expected one portable trace in $case_dir"
  [[ -s $case_dir/traces/$trace_file ]] || fail "Missing processed trace: $trace_file"
  printf '%s\t%s\t%s\t%s\n' "$family" "$work" "$layout" "$case_name" >>"$out/cases.partial.tsv"
}

for n in "${sizes[@]}"; do
  capture_case matmul "$n" - "N$n" "$out/matmul" "$n"
done
for repeats in "${ffma_repeats[@]}"; do
  for layout in mixed same; do
    capture_case ffma "$repeats" "$layout" "ffma-$layout-$repeats" \
      "$out/ffma-run" "$out/ffma-$layout.cubin" "$repeats"
  done
done
nvidia-smi -i "$gpu_id" -q >"$out/gpu-after.txt"
mv "$out/cases.partial.tsv" "$out/cases.tsv"
printf 'Capture complete: %s\n' "$out"
