#!/usr/bin/env python3
"""Change the sole consumer USETMAXREG immediate in an uncompressed executable."""
import argparse
import os
import re
import struct
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('binary', type=Path)
p.add_argument('sass', type=Path)
p.add_argument('output', type=Path)
p.add_argument('registers', type=int)
a = p.parse_args()
if a.registers not in range(24, 257, 8):
    p.error('register count must be a multiple of 8 from 24 to 256')

# The value is an 8-bit field in the low 64 bits for the checked SM90 SASS
# encoding. Fail closed if nvcc or cuobjdump produces a different encoding.
lines = a.sass.read_text().splitlines()
matches = []
for i, line in enumerate(lines):
    m = re.match(r'^\s*/\*[0-9a-fA-F]+\*/\s*USETMAXREG\.TRY_ALLOC\.CTAPOOL\s+UP0,\s*(0x[0-9a-fA-F]+|\d+)\s*;\s*/\*\s*(0x[0-9a-fA-F]+)\s*\*/', line)
    if not m:
        continue
    ctrl = re.fullmatch(r'\s*/\*\s*(0x[0-9a-fA-F]+)\s*\*/\s*', lines[i + 1] if i + 1 < len(lines) else '')
    if not ctrl:
        raise SystemExit('Missing instruction control encoding')
    matches.append((int(m.group(1), 0), int(m.group(2), 0), int(ctrl.group(1), 0)))
if len(matches) != 1:
    raise SystemExit(f'Expected exactly one consumer allocation, found {len(matches)}')
old_count, low, control = matches[0]
if old_count != 232 or ((low >> 32) & 0xff) != old_count or a.registers == 256:
    raise SystemExit('Unexpected baseline encoding or unsupported 256-register immediate')
original = struct.pack('<QQ', low, control)
replacement = struct.pack('<QQ', (low & ~(0xff << 32)) | (a.registers << 32), control)
binary = a.binary.read_bytes()
if binary.count(original) != 1:
    raise SystemExit('Instruction encoding is missing or not unique in the executable')
offset = binary.index(original)
patched = binary[:offset] + replacement + binary[offset + len(original):]
if sum(x != y for x, y in zip(binary, patched)) != (0 if a.registers == old_count else 1):
    raise SystemExit('Unexpected number of changed bytes')
with a.output.open('xb') as f:
    f.write(patched)
os.chmod(a.output, a.binary.stat().st_mode & 0o777)
print(f'offset=0x{offset:x} consumer_registers={old_count}->{a.registers}')
