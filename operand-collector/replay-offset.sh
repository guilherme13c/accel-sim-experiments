#!/bin/bash
# Replay a completed capture on a host with Accel-Sim already built.
set -euo pipefail
export LC_ALL=C

fail() { printf '%s\n' "$*" >&2; exit 1; }

[[ $# == 1 || $# == 2 ]] || fail "Usage: bash replay-offset.sh CAPTURE_DIR [OUTPUT_DIR]"
capture=$(cd "$1" && pwd)
[[ -s $capture/cases.tsv && -s $capture/device.txt ]] || fail "Capture is incomplete: $capture"
read -r device <"$capture/device.txt"
[[ $device == H100 || $device == H200 ]] || fail "Unsupported capture device: $device"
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

# Snapshot the device baseline; compare both collector and sub-core settings.
configs=$out/configs
mkdir -p "$configs"
cp -R "$repo/gpu-simulator/gpgpu-sim/configs/tested-cfgs/SM90_$device" "$configs/base"
cp "$repo/gpu-simulator/configs/tested-cfgs/SM90_$device/trace.config" "$configs/base/"
clock_mhz=$(awk '$1 == "-gpgpu_clock_domains" { split($2, clocks, ":"); print clocks[1] }' "$configs/base/gpgpusim.config")
[[ $clock_mhz =~ ^[0-9]+([.][0-9]+)?$ ]] && awk -v clock="$clock_mhz" 'BEGIN { exit !(clock > 0) }' || fail "Invalid simulator core clock"
baseline_banks=$(awk '$1 == "-gpgpu_num_reg_banks" { print $2 }' "$configs/base/gpgpusim.config")
[[ $baseline_banks == 64 ]] || fail "Offset layouts require the 64-bank baseline"
variants=()
for collector in detailed simple; do
  model=0
  [[ $collector == simple ]] && model=1
  for subcore in 0 1; do
    variant=$collector-subcore-$subcore-banks-$baseline_banks
    variants+=("$variant")
    cp -R "$configs/base" "$configs/$variant"
    awk '$1 != "-gpgpu_opndcoll_model" && $1 != "-gpgpu_sub_core_model"' "$configs/base/gpgpusim.config" >"$configs/$variant/gpgpusim.config"
    printf '\n-gpgpu_opndcoll_model %s\n-gpgpu_sub_core_model %s\n' "$model" "$subcore" >>"$configs/$variant/gpgpusim.config"
  done
done

printf 'device,repeats,layout,collector,subcore,register_banks,hardware_median_us,sim_cycles,sim_instructions,sim_us,signed_error_pct\n' >"$out/ffma-results.partial.csv"

tail -n +2 "$capture/cases.tsv" | while IFS=$'\t' read -r family work layout case_name; do
  case_dir=$capture/$case_name
  trace_list=$case_dir/traces/kernelslist.g
  [[ -s $trace_list ]] || fail "Missing processed trace: $trace_list"
  [[ $family == ffma && ( $layout == o1 || $layout == o16 || $layout == o64 ) ]] || fail "Unexpected case: $family $layout"
  target=collector_ffma
  csv=$out/ffma-results.partial.csv
  median=$(awk -F, 'NR > 1 {print $3}' "$case_dir/hardware.csv" | sort -n |
    awk '{ samples[NR]=$1 } END {
            if (NR != 30 || samples[1] <= 0) exit 1
            printf "%.9g\n", (samples[15]+samples[16])/2
        }') || fail "Invalid hardware timings: $case_dir/hardware.csv"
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
# Verify all three layouts have the same dynamic instruction count for each
# repetition and simulator configuration, independently of timing.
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
mv "$out/ffma-results.partial.csv" "$out/ffma-results.csv"
printf 'Replay results: %s\n' "$out"
