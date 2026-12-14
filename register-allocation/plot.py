#!/usr/bin/env python3
"""Plot CUPTI kernel duration against consumer warpgroup register request."""
import argparse
import csv
import random
import re
from pathlib import Path
from statistics import median
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument('run', type=Path, help='completed run directory')
p.add_argument('--output', type=Path, required=True)
p.add_argument('--baseline', type=int, help='plot percent speedup relative to this register request')
a = p.parse_args()
if not (a.run / 'COMPLETE').exists():
    p.error('run is not complete')
rng = random.Random(42)
try:
    counts = [int(value) for value in (a.run / 'registers.txt').read_text().split()]
except (OSError, ValueError) as exc:
    p.error(f'invalid register manifest: {exc}')
if len(counts) < 2 or len(set(counts)) != len(counts):
    p.error('register manifest must contain at least two unique values')
points = []
measurements = {}
shape = None
for count in counts:
    output = (a.run / f'r{count}' / 'output.log').read_text()
    match = re.search(r'^GEMM M=(\d+) N=(\d+) K=(\d+)$', output, re.MULTILINE)
    if not match:
        p.error(f'missing problem shape in r{count}/output.log')
    current_shape = tuple(map(int, match.groups()))
    if shape is not None and shape != current_shape:
        p.error(f'inconsistent problem shape in r{count}/output.log')
    shape = current_shape
    path = a.run / f'r{count}' / 'cupti.csv'
    with path.open(newline='') as f:
        values = [int(row['cupti_kernel_duration_ns']) / 1000 for row in csv.DictReader(f)]
    if len(values) != 30 or min(values) <= 0:
        p.error(f'invalid samples: {path}')
    measurements[count] = values
if a.baseline is not None and a.baseline not in measurements:
    p.error(f'baseline {a.baseline} not in register manifest')
for count, values in measurements.items():
    if a.baseline is None:
        value = median(values)
        boot = sorted(median(rng.choices(values, k=len(values))) for _ in range(10000))
    elif count == a.baseline:
        points.append((count, 0, 0, 0))
        continue
    else:
        baseline = measurements[a.baseline]
        value = 100 * (median(baseline) / median(values) - 1)
        boot = sorted(100 * (median(rng.choices(baseline, k=len(baseline))) /
                             median(rng.choices(values, k=len(values))) - 1)
                      for _ in range(10000))
    points.append((count, value, min(boot[250], value), max(boot[9749], value)))
points.sort()
x, y, lo, hi = zip(*points)
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.errorbar(x, y, yerr=[[v-l for v,l in zip(y,lo)], [h-v for v,h in zip(y,hi)]], marker='o', capsize=4)
if a.baseline is None:
    ylabel = 'Kernel duration (µs)'
else:
    ylabel = f'Speedup vs {a.baseline} registers (%)'
    ax.axhline(0, color='black', linewidth=.8, alpha=.5)
ax.set(xlabel='Consumer register request per thread', ylabel=ylabel,
       title=f'{a.run.name}: {shape[0]} × {shape[1]} matmul (K={shape[2]})')
ax.set_xticks(x)
ax.grid(alpha=.25)
fig.tight_layout()
a.output.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(a.output, dpi=180)
