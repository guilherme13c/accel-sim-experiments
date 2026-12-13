#!/usr/bin/env python3
"""Reject builds with instruction changes beyond the consumer register request."""
import re
import sys
from pathlib import Path

def instructions(path):
    result = []
    for line in Path(path).read_text().splitlines():
        match = re.match(r'^\s*/\*[0-9a-fA-F]+\*/\s*(.*?)\s*;\s*/\*\s*(0x[0-9a-fA-F]+)\s*\*/', line)
        if match:
            result.append([match.group(1).strip(), match.group(2).lower(), None])
        else:
            control = re.match(r'^\s*/\*\s*(0x[0-9a-fA-F]+)\s*\*/\s*$', line)
            if control and result and result[-1][2] is None:
                result[-1][2] = control.group(1).lower()
    if not result:
        raise SystemExit(f'No SASS instructions in {path}')
    if any(item[2] is None for item in result):
        raise SystemExit(f'Missing instruction control encoding in {path}')
    return result

if len(sys.argv) < 3:
    raise SystemExit('usage: check-sass.py BASELINE.sass VARIANT.sass ...')
base = instructions(sys.argv[1])
for path in sys.argv[2:]:
    other = instructions(path)
    if len(base) != len(other):
        raise SystemExit(f'{path}: instruction counts differ')
    changes = [(a, b) for a, b in zip(base, other) if a != b]
    if len(changes) != 1:
        raise SystemExit(f'{path}: expected one changed SASS instruction, got {len(changes)}: {changes[:5]}')
    left_encoding, right_encoding = changes[0]
    left, right = left_encoding[0], right_encoding[0]
    if left_encoding[2] != right_encoding[2]:
        raise SystemExit(f'{path}: allocation instruction control encoding changed')
    if not all('USETMAXREG.TRY_ALLOC' in line for line in (left, right)):
        raise SystemExit(f'{path}: unexpected changed instruction: {left} / {right}')
    # Only the immediate may change, preserving opcode, predicate and operands.
    normalize = lambda s: re.sub(r'0x[0-9a-fA-F]+|\b\d+\b', '#', s)
    if normalize(left) != normalize(right):
        raise SystemExit(f'{path}: non-immediate instruction change: {left} / {right}')
    print(f'{path}: {left} -> {right}')
