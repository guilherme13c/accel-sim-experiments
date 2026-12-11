#!/bin/bash
# Replay a completed capture on a host with Accel-Sim already built.
set -euo pipefail
export LC_ALL=C

fail() { printf '%s\n' "$*" >&2; exit 1; }

[[ $# == 1 || $# == 2 ]] || fail "Usage: bash replay.sh CAPTURE_DIR [OUTPUT_DIR]"
capture=$(cd "$1" && pwd)
[[ -s $capture/cases.tsv && -s $capture/device.txt ]] || fail "Capture is incomplete: $capture"
read -r device <"$capture/device.txt"
[[ $device == H100 || $device == H200 ]] || fail "Unsupported capture device: $device"
suite=legacy
if [[ -f $capture/measurement-run.txt ]]; then
  suite=cupti
  [[ -s $capture/measurement-run.txt && -s $capture/benchmarks.sha256 ]] ||
    fail "Missing CUPTI capture provenance: $capture"
elif awk -F '\t' '$1 == "ffma" && $3 ~ /^(o1|o16|o64)$/ { offset = 1 } END { exit !offset }' "$capture/cases.tsv"; then
  suite=offset
fi
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "${ACCEL_SIM_ROOT:-$script_dir/../..}" && pwd)
sim=$repo/gpu-simulator/bin/release/accel-sim.out
[[ -x $sim ]] || fail "Build Accel-Sim on this host first: $sim"
out=${2:-$capture/replay}
mkdir "$out"
out=$(cd "$out" && pwd)
git -C "$repo" rev-parse HEAD >"$out/accel-sim-revision.txt"
git -C "$repo/gpu-simulator/gpgpu-sim" rev-parse HEAD >"$out/gpgpu-sim-revision.txt"
sha256sum "$sim" >"$out/simulator-sha256.txt"
if [[ $suite == cupti ]]; then
  cp "$capture/measurement-run.txt" "$capture/benchmarks.sha256" "$out/"
  printf '%s\n' "${capture##*/}" >"$out/trace-run.txt"
fi
if [[ $suite != offset ]]; then
  printf 'device,n,collector,subcore,register_banks,hardware_median_us,sim_cycles,sim_instructions,sim_us,signed_error_pct\n' >"$out/results.partial.csv"
fi

# Snapshot the device baseline; compare both collector and sub-core settings.
configs=$out/configs
mkdir -p "$configs"
cp -R "$repo/gpu-simulator/gpgpu-sim/configs/tested-cfgs/SM90_$device" "$configs/base"
cp "$repo/gpu-simulator/configs/tested-cfgs/SM90_$device/trace.config" "$configs/base/"
clock_mhz=$(awk '$1 == "-gpgpu_clock_domains" { split($2, clocks, ":"); print clocks[1] }' "$configs/base/gpgpusim.config")
[[ $clock_mhz =~ ^[0-9]+([.][0-9]+)?$ ]] && awk -v clock="$clock_mhz" 'BEGIN { exit !(clock > 0) }' || fail "Invalid simulator core clock"
baseline_banks=$(awk '$1 == "-gpgpu_num_reg_banks" { print $2 }' "$configs/base/gpgpusim.config")
if [[ $suite == legacy ]]; then
  schedulers=$(awk '$1 == "-gpgpu_num_sched_per_core" { print $2 }' "$configs/base/gpgpusim.config")
  stress_banks=16
  [[ $baseline_banks =~ ^[1-9][0-9]*$ && $schedulers =~ ^[1-9][0-9]*$ ]] &&
    ((stress_banks < baseline_banks && stress_banks % schedulers == 0 && baseline_banks % schedulers == 0)) ||
    fail "Register-bank counts must be divisible by the number of schedulers"
else
  [[ $baseline_banks == 64 ]] || fail "Offset layouts require the 64-bank baseline"
fi
variants=()
for collector in detailed simple; do
  model=0
  [[ $collector == simple ]] && model=1
  bank_counts=("$baseline_banks")
  if [[ $suite == legacy && $collector == detailed ]]; then
    bank_counts+=("$stress_banks")
  fi
  for subcore in 0 1; do
    for banks in "${bank_counts[@]}"; do
      variant=$collector-subcore-$subcore-banks-$banks
      variants+=("$variant")
      cp -R "$configs/base" "$configs/$variant"
      awk '$1 != "-gpgpu_opndcoll_model" && $1 != "-gpgpu_sub_core_model" && $1 != "-gpgpu_num_reg_banks"' \
        "$configs/base/gpgpusim.config" >"$configs/$variant/gpgpusim.config"
      printf '\n-gpgpu_opndcoll_model %s\n-gpgpu_sub_core_model %s\n-gpgpu_num_reg_banks %s\n' \
        "$model" "$subcore" "$banks" >>"$configs/$variant/gpgpusim.config"
    done
  done
done

printf 'device,repeats,layout,collector,subcore,register_banks,hardware_median_us,sim_cycles,sim_instructions,sim_us,signed_error_pct\n' >"$out/ffma-results.partial.csv"

tail -n +2 "$capture/cases.tsv" | while IFS=$'\t' read -r family work layout case_name; do
  case_dir=$capture/$case_name
  trace_list=$case_dir/traces/kernelslist.g
  [[ -s $trace_list ]] || fail "Missing processed trace: $trace_list"
  case $family in
    matmul)
      [[ $suite != offset ]] || fail "Unexpected matrix case: $case_name"
      if [[ $suite == cupti ]]; then
        [[ $work =~ ^(32|64|128|192|256)$ && $layout == - && $case_name == "N$work" ]] ||
          fail "Unexpected CUPTI matrix case: $case_name"
      fi
      target=collector_matmul
      layout=
      csv=$out/results.partial.csv
      ;;
    ffma)
      if [[ $suite != legacy ]]; then
        [[ $layout =~ ^(o1|o16|o64)$ && $case_name == "ffma-$layout-$work" ]] ||
          fail "Unexpected FFMA case: $case_name"
      fi
      if [[ $suite == cupti ]]; then
        [[ $work =~ ^(256|1024|4096)$ ]] || fail "Unexpected CUPTI FFMA repeat count: $work"
      fi
      target=collector_ffma
      csv=$out/ffma-results.partial.csv
      ;;
    *) fail "Unexpected benchmark family: $family" ;;
  esac
  if [[ $suite == cupti ]]; then
    median=$(awk -F, '
      NR == 1 { if ($0 != "sample,cupti_kernel_duration_ns") exit 1; next }
      NF != 2 || $1 !~ /^[0-9]+$/ || $1 != NR-2 || $2 !~ /^[1-9][0-9]*$/ { exit 1 }
      { print $2 }
    ' "$case_dir/cupti.csv" | sort -n |
      awk '{ samples[NR]=$1 } END {
        if (NR != 30) exit 1
        printf "%.9g\n", (samples[15]+samples[16])/2000
      }') || fail "Invalid CUPTI timings: $case_dir/cupti.csv"
  else
    median=$(awk -F, 'NR > 1 {print $3}' "$case_dir/hardware.csv" | sort -n |
    awk '{ samples[NR]=$1 } END {
            if (NR != 30 || samples[1] <= 0) exit 1
            printf "%.9g\n", (samples[15]+samples[16])/2
        }') || fail "Invalid hardware timings: $case_dir/hardware.csv"
  fi
  mkdir "$out/$case_name"
  reference_instructions=
  for variant in "${variants[@]}"; do
    IFS=- read -r collector _ subcore _ banks <<<"$variant"
    run_dir=$out/$case_name/$variant
    cp -R "$configs/$variant" "$run_dir"
    printf 'Simulating %s %s %s\n' "$device" "${case_dir##*/}" "$variant"
    (
      cd "$run_dir"
      "$sim" -trace "$trace_list" -config gpgpusim.config -config trace.config >sim.log 2>&1
    )
    stats=$(awk -v target_name="$target" '
            /^launching kernel name: / { launches++; if (index($0, target_name)) target++ }
            $1 == "gpu_sim_cycle" && $2 == "=" { cycles = $3 }
            $1 == "gpu_sim_insn" && $2 == "=" { instructions = $3 }
            /break due to reaching the maximum cycles/ { truncated = 1 }
            END {
                if (truncated || launches != 1 || target != 1 || cycles <= 0 || instructions <= 0) exit 1
                print cycles, instructions
            }' "$run_dir/sim.log") || fail "Incomplete simulation: $run_dir/sim.log"
    read -r cycles instructions <<<"$stats"
    reference_instructions=${reference_instructions:-$instructions}
    [[ $instructions == "$reference_instructions" ]] || fail "Instruction count mismatch: $run_dir/sim.log"
    awk -v gpu="$device" -v work="$work" -v layout="$layout" -v collector="$collector" -v subcore="$subcore" -v banks="$banks" \
      -v hw="$median" -v cycles="$cycles" -v insn="$instructions" -v clock="$clock_mhz" 'BEGIN {
                us = cycles / clock
                printf "%s,%d,", gpu, work
                if (layout != "") printf "%s,", layout
                printf "%s,%d,%d,%.6f,%s,%s,%.6f,%.6f\n", collector, subcore, banks, hw, cycles, insn, us, 100*(us-hw)/hw
            }' >>"$csv"
  done
done
# Match dynamic instruction counts across register layouts.
if [[ $suite == legacy ]]; then
  awk -F, '
    $3 == "mixed" { instructions[$2,$4,$5,$6] = $9 }
    $3 == "same" && instructions[$2,$4,$5,$6] != $9 { exit 1 }
  ' "$out/ffma-results.partial.csv" || fail "FFMA layouts produced different dynamic instruction counts"
else
  python3 - "$out/ffma-results.partial.csv" <<'PYCODE'
import csv, sys
from collections import defaultdict
by_case = defaultdict(dict)
for r in csv.DictReader(open(sys.argv[1], newline="")):
    key = (r["repeats"], r["collector"], r["subcore"], r["register_banks"])
    if r["layout"] in by_case[key]:
        raise SystemExit(f"Duplicate layout: {key} {r['layout']}")
    by_case[key][r["layout"]] = r["sim_instructions"]
if not by_case or any(set(v) != {"o1", "o16", "o64"} or len(set(v.values())) != 1 for v in by_case.values()):
    raise SystemExit("Missing offset layout or instruction count mismatch")
PYCODE
fi
if [[ $suite == cupti ]]; then
  [[ $(wc -l <"$out/results.partial.csv") -eq 21 && $(wc -l <"$out/ffma-results.partial.csv") -eq 37 ]] ||
    fail "Expected 20 matrix and 36 FFMA results for $device"
fi
if [[ $suite != offset ]]; then
  mv "$out/results.partial.csv" "$out/results.csv"
fi
mv "$out/ffma-results.partial.csv" "$out/ffma-results.csv"
if [[ $suite == cupti ]]; then
  touch "$out/COMPLETE"
fi
printf 'Replay results: %s\n' "$out"
