#!/bin/bash
#SBATCH --job-name=collector
#SBATCH --account=csc_5001
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --time=00:30:00
#SBATCH --output=collector-cupti-%j.log
set -euo pipefail
export LC_ALL=C

fail() {
  printf '%s\n' "$*" >&2; exit 1
}
device=${1:-}
[[ $# == 1 && ($device == H100 || $device == H200) ]] || fail "Usage: sbatch operand-collector/run-cupti.sbatch H100|H200"
root=${SLURM_SUBMIT_DIR:-$PWD}
bench=$root/operand-collector
cuda_bin=$(dirname "$(readlink -f "$(command -v nvcc)")")
cuda_root=$(cd "$cuda_bin/.." && pwd)
samples=${CUPTI_SAMPLES_DIR:-$cuda_root/extras/CUPTI/samples}
util=$samples/extensions
[[ -f $util/src/profilerhost_util/Eval.cpp && -f $util/src/profilerhost_util/Metric.cpp ]] ||
  fail "CUPTI sample helper sources not found in $samples; set CUPTI_SAMPLES_DIR to the CUDA 12.4 CUPTI samples directory."
gpu_id=${SLURM_JOB_GPUS:-${CUDA_VISIBLE_DEVICES:-}}
[[ -n $gpu_id && $gpu_id != *,* ]] || fail "Expected one allocated GPU"
gpu=$(nvidia-smi -i "$gpu_id" --query-gpu=name,uuid,driver_version --format=csv,noheader)
[[ $gpu == *"$device"* ]] || fail "Expected $device, allocated GPU is $gpu"

out=$bench/runs/cupti-${SLURM_JOB_ID:?Submit via sbatch}-$device
mkdir -p "$(dirname "$out")"
mkdir "$out"
printf '%s\n' "$gpu" >"$out/gpu.txt"
nvcc --version >"$out/cuda.txt"
nvidia-smi -i "$gpu_id" -q >"$out/gpu-before.txt"
python3 "$bench/make-ffma-offsets.py" "$out" >"$out/ffma-offset-layouts.log"

includes=(-I"$bench" -I"$cuda_root/include" -I"$cuda_root/extras/CUPTI/include"
  -I"$util/include/profilerhost_util" -I"$util/include/c_util" -I"$samples/common")
libs=(-L"$cuda_root/lib64" -L"$cuda_root/lib64/stubs" -L"$cuda_root/extras/CUPTI/lib64"
  -lcuda -lcupti -lnvperf_host -lnvperf_target)
helpers=("$util/src/profilerhost_util/Eval.cpp" "$util/src/profilerhost_util/Metric.cpp")
export LD_LIBRARY_PATH="$cuda_root/lib64:$cuda_root/extras/CUPTI/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
nvcc -std=c++17 -O3 "${includes[@]}" "$bench/ffma-offset-run.cu" "${helpers[@]}" "${libs[@]}" -o "$out/ffma-cupti" >"$out/ffma-build.log" 2>&1
nvcc -std=c++17 -arch=sm_90a -O3 -lineinfo "${includes[@]}" "$bench/matmul.cu" "${helpers[@]}" "${libs[@]}" -o "$out/matmul-cupti" >"$out/matmul-build.log" 2>&1
cuobjdump --dump-sass "$out/matmul-cupti" >"$out/matmul-cupti.sass"
sha256sum "$bench/cupti-profile.h" "$bench/matmul.cu" "$bench/ffma-offset-run.cu" \
  "$bench/make-ffma-offsets.py" "$out/ffma-cupti" "$out/matmul-cupti" \
  "$out/ffma-o1.cubin" "$out/ffma-o16.cubin" "$out/ffma-o64.cubin" >"$out/sha256.txt"

capture() {
  local name=$1; shift
  printf 'Profiling %s %s\n' "$device" "$name"
  mkdir "$out/$name"
  "$@" >"$out/$name/cupti.partial.csv" 2>"$out/$name/cupti.log"
  mv "$out/$name/cupti.partial.csv" "$out/$name/cupti.csv"
}
for n in 32 64 128 192 256; do
  capture "N$n" "$out/matmul-cupti" "$n"
done
for repeats in 256 1024 4096; do
  for layout in o1 o16 o64; do
    capture "ffma-$layout-$repeats" "$out/ffma-cupti" "$out/ffma-$layout.cubin" "$repeats"
  done
done
nvidia-smi -i "$gpu_id" -q >"$out/gpu-after.txt"
touch "$out/COMPLETE"
printf 'Capture complete: %s\n' "$out"
