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
[[ $# == 1 && ($device == H100 || $device == H200) ]] || fail "Usage: sbatch operand-collector/run.sbatch H100|H200"
[[ ${CUPTI_DEBUG:-0} != 1 || ${CUPTI_SMOKE_TEST:-0} == 1 ]] || fail "CUPTI_DEBUG=1 requires CUPTI_SMOKE_TEST=1"
root=${SLURM_SUBMIT_DIR:-$PWD}
bench=$root/operand-collector
cuda_bin=$(dirname "$(readlink -f "$(command -v nvcc)")")
cuda_root=$(cd "$cuda_bin/.." && pwd)
multiarch=$(gcc -dumpmachine)
cuda_lib=${CUPTI_LIBRARY_DIR:-}
if [[ -z $cuda_lib ]]; then
  for candidate in "$cuda_root/extras/CUPTI/lib64" "$cuda_root/targets/$(uname -m)-linux/lib" \
                   "$cuda_root/lib64" "$cuda_root/lib/$multiarch"; do
    if [[ -f $candidate/libcupti.so ]]; then
      cuda_lib=$candidate
      break
    fi
  done
fi
[[ -n $cuda_lib && -f $cuda_lib/libcupti.so ]] ||
  fail "CUPTI library not found for $cuda_root; set CUPTI_LIBRARY_DIR to a matching toolkit directory."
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
python3 "$bench/make-ffma-offsets.py" "$out/clock-cubins" --clock >"$out/ffma-clock-layouts.log"

includes=(-I"$bench" -I"$cuda_root/include" -I"$cuda_root/extras/CUPTI/include")
libs=(-L"$cuda_lib" -L"$cuda_root/lib64" -L"$cuda_root/lib64/stubs" -lcuda -lcupti)
export LD_LIBRARY_PATH="$cuda_lib:$cuda_root/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
nvcc -std=c++17 -O3 "${includes[@]}" "$bench/ffma-offset-run.cu" "${libs[@]}" -o "$out/ffma-cupti" >"$out/ffma-build.log" 2>&1
nvcc -std=c++17 -arch=sm_90a -O3 -lineinfo "${includes[@]}" "$bench/matmul.cu" "${libs[@]}" -o "$out/matmul-cupti" >"$out/matmul-build.log" 2>&1
printf '%s\n' "$cuda_lib" >"$out/cupti-library-dir.txt"
ldd "$out/matmul-cupti" >"$out/matmul-libraries.txt" 2>&1 || true
if [[ ${CUPTI_DEBUG:-0} == 1 ]]; then
  command -v gdb >/dev/null || fail "CUPTI_DEBUG=1 requires gdb on the compute node"
fi
cuobjdump --dump-sass "$out/matmul-cupti" >"$out/matmul-cupti.sass"
sha256sum "$bench/collector-measure.h" "$bench/matmul.cu" "$bench/ffma-offset-run.cu" \
  "$bench/make-ffma-offsets.py" "$out/ffma-cupti" "$out/matmul-cupti" \
  "$out"/ffma-o{1,16,64}.cubin "$out"/clock-cubins/ffma-o{1,16,64}.cubin >"$out/sha256.txt"

capture() {
  local name=$1 kind=$2
  shift 2
  printf 'Measuring %s %s (%s)\n' "$device" "$name" "$kind"
  mkdir -p "$out/$name"
  if [[ ${CUPTI_DEBUG:-0} == 1 ]]; then
    gdb -batch --return-child-result -ex run -ex 'thread apply all bt' --args "$@" \
      >"$out/$name/$kind-debug.log" 2>"$out/$name/$kind.log"
  else
    "$@" >"$out/$name/$kind.partial.csv" 2>"$out/$name/$kind.log"
    mv "$out/$name/$kind.partial.csv" "$out/$name/$kind.csv"
  fi
}
capture_matmul() {
  local n=$1
  capture "N$n" cupti "$out/matmul-cupti" "$n"
  capture "N$n" cycles "$out/matmul-cupti" "$n" --cycles
}
if [[ ${CUPTI_SMOKE_TEST:-0} == 1 ]]; then
  capture_matmul 32
  capture ffma-o1-256 cupti "$out/ffma-cupti" "$out/ffma-o1.cubin" 256
  capture ffma-o1-256 cycles "$out/ffma-cupti" "$out/clock-cubins/ffma-o1.cubin" 256 --cycles
  touch "$out/SMOKE_COMPLETE"
  printf 'Smoke test complete: %s\n' "$out"
  exit 0
fi
for n in 32 64 128 192 256; do
  capture_matmul "$n"
done
for repeats in 256 1024 4096; do
  for layout in o1 o16 o64; do
    capture "ffma-$layout-$repeats" cupti "$out/ffma-cupti" "$out/ffma-$layout.cubin" "$repeats"
    capture "ffma-$layout-$repeats" cycles "$out/ffma-cupti" "$out/clock-cubins/ffma-$layout.cubin" "$repeats" --cycles
  done
done
nvidia-smi -i "$gpu_id" -q >"$out/gpu-after.txt"
touch "$out/COMPLETE"
printf 'Capture complete: %s\n' "$out"
