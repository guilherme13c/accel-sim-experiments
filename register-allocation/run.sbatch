#!/bin/bash
#SBATCH --job-name=register-allocation
#SBATCH --account=csc_5001
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --time=00:45:00
#SBATCH --output=register-allocation-%j.log
set -euo pipefail
export LC_ALL=C
fail() { printf '%s\n' "$*" >&2; exit 1; }
device=${1:-}
[[ $# == 1 && ( $device == H100 || $device == H200 ) ]] || fail 'Usage: sbatch register-allocation/run.sbatch H100|H200'
root=${SLURM_SUBMIT_DIR:-$PWD}
bench=$root/register-allocation
cutlass=${CUTLASS_DIR:?Set CUTLASS_DIR to a checkout of CUTLASS v3.5.1}
cutlass=$(cd "$cutlass" && pwd)
revision=$(git -C "$cutlass" rev-parse HEAD)
[[ $revision == f7b19de32c5d1f3cedfc735c2849f12b537522ee ]] || fail 'CUTLASS_DIR must be the v3.5.1 checkout.'
[[ -z $(git -C "$cutlass" status --porcelain --untracked-files=no) ]] || fail 'CUTLASS checkout has modified tracked files.'
cuda_root=$(cd "$(dirname "$(readlink -f "$(command -v nvcc)")")/.." && pwd)
multiarch=$(gcc -dumpmachine)
cuda_lib=${CUPTI_LIBRARY_DIR:-}
if [[ -z $cuda_lib ]]; then
  for candidate in "$cuda_root/extras/CUPTI/lib64" "$cuda_root/targets/$(uname -m)-linux/lib" "$cuda_root/lib64" "$cuda_root/lib/$multiarch"; do
    if [[ -f $candidate/libcupti.so ]]; then cuda_lib=$candidate; break; fi
  done
fi
[[ -n $cuda_lib && -f $cuda_lib/libcupti.so ]] || fail 'Set CUPTI_LIBRARY_DIR to the toolkit CUPTI library directory.'
export LD_LIBRARY_PATH="$cuda_lib:$cuda_root/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
gpu_id=${SLURM_JOB_GPUS:-${CUDA_VISIBLE_DEVICES:-}}
[[ -n $gpu_id && $gpu_id != *,* ]] || fail 'Expected one allocated GPU.'
gpu=$(nvidia-smi -i "$gpu_id" --query-gpu=name,uuid,driver_version --format=csv,noheader)
[[ $gpu == *"$device"* ]] || fail "Expected $device, allocated GPU: $gpu"
out=$bench/runs/cupti-${SLURM_JOB_ID:?Submit via sbatch}-$device
mkdir -p "$(dirname "$out")"
mkdir "$out"
printf '%s\n' "$gpu" >"$out/gpu.txt"
printf '%s\n' "$revision" >"$out/cutlass-revision.txt"
nvcc --version >"$out/cuda.txt"
nvidia-smi -i "$gpu_id" -q >"$out/gpu-before.txt"

# The first value is the unmodified CUTLASS baseline. The other values are
# candidates; matching SASS and a correct result do not prove their safety.
# 40 registers per thread remain fixed for the producer warpgroup.
candidates=(232 224 216 208 200 192)
if [[ ${REGISTER_SMOKE_TEST:-0} == 1 ]]; then
  candidates=(232)
fi
printf '%s\n' "${candidates[@]}" >"$out/candidates.txt"
for count in "${candidates[@]}"; do
  dir=$out/r$count
  mkdir "$dir"
  python3 "$bench/prepare.py" "$cutlass" "$dir" "$count"
  echo "Compiling consumer allocation $count"
  nvcc -std=c++17 -arch=sm_90a -O3 -lineinfo --expt-relaxed-constexpr -Xptxas=-v \
    -I"$dir/include" -I"$bench" -I"$cutlass/include" \
    -I"$cutlass/tools/util/include" -I"$cutlass/examples/common" \
    -I"$cuda_root/include" -I"$cuda_root/extras/CUPTI/include" \
    "$dir/gemm.cu" -L"$cuda_lib" -L"$cuda_root/lib64" -L"$cuda_root/lib64/stubs" \
    -lcupti -lcuda -o "$dir/gemm" >"$dir/build.log" 2>&1 || {
      [[ $count != "${candidates[0]}" ]] || fail "Baseline build failed: $dir/build.log"
      printf 'Build failed for r%s; see %s\n' "$count" "$dir/build.log"
      continue
    }
  cuobjdump --dump-sass "$dir/gemm" >"$dir/gemm.sass"
  cuobjdump --dump-resource-usage "$dir/gemm" >"$dir/resources.txt"
  sed '/^identifier = /d' "$dir/resources.txt" >"$dir/resources-normalized.txt"
  sha256sum "$dir/gemm" >"$dir/sha256.txt"
done
baseline=${candidates[0]}
registers=("$baseline")
: >"$out/rejected.txt"
for count in "${candidates[@]:1}"; do
  dir=$out/r$count
  if [[ ! -s $dir/gemm.sass ]]; then
    printf 'r%s: build failed (see r%s/build.log)\n' "$count" "$count" | tee -a "$out/rejected.txt"
    continue
  fi
  if ! cmp -s "$out/r$baseline/resources-normalized.txt" "$dir/resources-normalized.txt"; then
    printf 'r%s: resource usage differs\n' "$count" | tee -a "$out/rejected.txt"
    continue
  fi
  if ! python3 "$bench/check-sass.py" "$out/r$baseline/gemm.sass" "$dir/gemm.sass" >"$dir/sass-check.txt" 2>&1; then
    printf 'r%s: SASS differs beyond the consumer allocation (see r%s/sass-check.txt)\n' "$count" "$count" | tee -a "$out/rejected.txt"
    continue
  fi
  registers+=("$count")
done
[[ ${REGISTER_SMOKE_TEST:-0} == 1 || ${#registers[@]} -ge 2 ]] || fail 'No comparable variants passed the SASS and resource checks.'
printf '%s\n' "${registers[@]}" >"$out/registers.txt"
for count in "${registers[@]}"; do
  dir=$out/r$count
  echo "Measuring $device consumer allocation $count"
  timeout "${REGISTER_CASE_TIMEOUT:-300}" "$dir/gemm" --m=4096 --n=4096 --k=4096 \
    >"$dir/output.log" 2>&1 || fail "Execution failed or timed out: $dir/output.log"
  grep -q 'Disposition: Passed' "$dir/output.log" || fail "Correctness check missing: $dir/output.log"
  awk '/^sample,cupti_kernel_duration_ns$/ {copy=1} copy && (/^sample,/ || /^[0-9]+,[0-9]+$/) {print}' "$dir/output.log" >"$dir/cupti.csv"
  [[ $(wc -l <"$dir/cupti.csv") == 31 ]] || fail "Expected 30 samples: $dir/cupti.csv"
done
nvidia-smi -i "$gpu_id" -q >"$out/gpu-after.txt"
if [[ ${REGISTER_SMOKE_TEST:-0} == 1 ]]; then
  touch "$out/SMOKE_COMPLETE"
  printf 'Smoke test complete: %s\n' "$out"
  exit 0
fi
touch "$out/COMPLETE"
printf 'Capture complete: %s\n' "$out"
