#!/usr/bin/env python3
"""Verify that the compiled SASS contains the requested consumer allocation."""
import re
import sys
from pathlib import Path

if len(sys.argv) != 3:
    raise SystemExit('usage: verify-allocation.py KERNEL.sass REGISTERS')
text = Path(sys.argv[1]).read_text()
matches = re.findall(r'\bUSETMAXREG\.TRY_ALLOC(?:\.\w+)*\s+[^;]*?\b(0x[0-9a-fA-F]+|\d+)\s*;', text)
expected = int(sys.argv[2])
if len(matches) != 1 or int(matches[0], 0) != expected:
    raise SystemExit(f'Expected one consumer allocation of {expected}; found {matches}')
print(f'Verified consumer allocation: {expected}')
