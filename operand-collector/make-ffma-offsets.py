#!/usr/bin/env python3
"""Build and verify matching Hopper FFMA cubins for register offsets 1, 16, 64."""
import re
import struct
import subprocess
import sys
from pathlib import Path

COUNT = 192
OFFSETS = (1, 16, 64)


def require(ok, message):
    if not ok:
        raise SystemExit(f"offset generator: {message}")


def run(*args):
    return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT)


def ptx(clock=False):
    clock_param = ', .param .u64 pclock' if clock else ''
    entry = 'collector_ffma_clock' if clock else 'collector_ffma'
    lines = [
        '.version 8.0', '.target sm_90a', '.address_size 64',
        f'.visible .entry {entry}(.param .u64 pin, .param .u64 pout, .param .u32 prepeats{clock_param}) {{',
        '.reg .pred %p;', '.reg .b32 %t, %i;', '.reg .b64 %in, %out, %idx;',
        f'.reg .f32 %v<{COUNT}>, %a<4>, %sum;',
    ]
    if clock:
        lines += ['.reg .b64 %start, %end, %clocks;', 'mov.u64 %start, %clock64;']
    lines += [
        'ld.param.u64 %in, [pin];', 'ld.param.u64 %out, [pout];',
        'ld.param.u32 %i, [prepeats];', 'mov.u32 %t, %tid.x;',
        f'mul.wide.u32 %idx, %t, {(COUNT + 1) * 4};',
        'add.u64 %in, %in, %idx;', 'add.u64 %out, %out, %idx;',
    ]
    # Distinct volatile loads remain live until the epilogue stores. The host
    # initializes every slot to one, so any selected source has the same value.
    lines += [f'ld.global.volatile.f32 %v{i}, [%in+{4*i}];' for i in range(COUNT)]
    # Force ptxas to schedule a real read of each loaded register before the
    # patched loop. A barrier alone does not prove its scoreboard readiness.
    lines += ['mov.f32 %sum, 0f00000000;']
    lines += [f'add.rn.f32 %sum, %sum, %v{i};' for i in range(COUNT)]
    lines += [f'st.global.volatile.f32 [%out+{4*COUNT}], %sum;']
    lines += ['bar.sync 0;']
    lines += [f'mov.f32 %a{i}, 0f00000000;' for i in range(4)]
    lines += ['LOOP:'] + [f'fma.rn.f32 %a{i%4}, %v0, %v1, %a{i%4};' for i in range(64)]
    lines += ['sub.u32 %i, %i, 1;', 'setp.ne.u32 %p, %i, 0;', '@%p bra LOOP;']
    lines += [f'st.global.volatile.f32 [%out+{4*i}], %v{i};' for i in range(COUNT)]
    lines += [f'st.global.volatile.f32 [%out+{4*i}], %a{i};' for i in range(4)]
    if clock:
        lines += ['mov.u64 %end, %clock64;', 'ld.param.u64 %clocks, [pclock];',
                  'mul.wide.u32 %idx, %t, 16;', 'add.u64 %clocks, %clocks, %idx;',
                  'st.global.v2.u64 [%clocks], {%start, %end};']
    return '\n'.join(lines + ['ret;', '}']) + '\n'


def ffmas(sass):
    return re.findall(
        r'/\*([0-9a-f]+)\*/\s+FFMA R(\d+), R(\d+)(?:\.reuse)?, '
        r'R(\d+)(?:\.reuse)?, R(\d+)(?:\.reuse)?\s*;\s*'
        r'/\* 0x([0-9a-f]+) \*/\s*/\* 0x([0-9a-f]+) \*/', sass)


def main(output, clock=False):
    output.mkdir(parents=True, exist_ok=True)
    template = output / 'ffma-offset-template.cubin'
    source = output / 'ffma-offset-template.ptx'
    source.write_text(ptx(clock))
    build = run('ptxas', '-arch=sm_90a', '-v', str(source), '-o', str(template))
    (output / 'ffma-offset-build.log').write_text(build)
    require(re.search(r'0 bytes spill stores, 0 bytes spill loads', build), 'register spills detected')
    sass = run('cuobjdump', '--dump-sass', str(template))
    (output / 'ffma-offset-template.sass').write_text(sass)
    rows = [(int(pc, 16), *map(int, (dst, x, y, acc)), int(lo, 16), int(hi, 16))
            for pc, dst, x, y, acc, lo, hi in ffmas(sass)]
    require(len(rows) == 64 and sass.count('FFMA ') == 64, 'expected exactly 64 register-only FFMAs')
    accumulators = {r[1] for r in rows}
    require(len(accumulators) == 4 and all(r[1] == r[4] for r in rows), 'unexpected accumulators')
    first, last = rows[0][0], rows[-1][0]
    insns = [(int(pc, 16), op.strip()) for pc, op in re.findall(r'/\*([0-9a-f]+)\*/\s+([^;]+);', sass)]
    if clock:
        reads = [pc for pc, op in insns if re.search(r'\bSR_CLOCKLO\b', op)]
        require(len(reads) == 2 and reads[0] < first < last < reads[1], 'clock reads must bracket the FFMAs')
    require(any(pc < first and re.search(r'\bBAR\.SYNC\b', op) for pc, op in insns), 'missing load-completion barrier')
    branches = [pc for pc, op in insns if re.fullmatch(r'@(?:U)?P\d+\s+BRA 0x' + format(first, 'x'), op)]
    require(len(branches) == 1 and branches[0] > last, 'unexpected loop shape')
    # A source is safe only when its final write before the loop is a load and
    # no loop-control instruction writes it. FFMA destinations are excluded.
    last_write = {}
    loop_writes = set()
    for pc, op in insns:
        m = re.match(r'(\S+)\s+R(\d+)\b', op)
        if not m:
            continue
        opcode, reg = m.group(1), int(m.group(2))
        if pc < first:
            last_write[reg] = opcode
        elif pc <= branches[0] and not opcode.startswith('FFMA'):
            loop_writes.add(reg)
    safe = {r for r, op in last_write.items() if op.startswith('LDG.')} - loop_writes - accumulators
    sections = run('readelf', '-SW', str(template))
    entry = 'collector_ffma_clock' if clock else 'collector_ffma'
    section = re.search(rf'\s\.text\.{entry}\s+PROGBITS\s+[0-9a-f]+\s+([0-9a-f]+)\s+([0-9a-f]+)', sections)
    require(section is not None, 'missing FFMA text section')
    start, size = (int(x, 16) for x in section.groups())
    original = template.read_bytes()
    for offset in OFFSETS:
        binary, expected = bytearray(original), []
        for pc, dst, x, y, acc, lo, hi in rows:
            # o1 uses neighbors on opposite sides; o16/o64 use two successive
            # negative offsets, as positive offsets may exceed R254.
            a, b = (acc - 1, acc + 1) if offset == 1 else (acc - offset, acc - 2*offset)
            require(a in safe and b in safe and a != b, f'o{offset}: R{acc}, R{a}, R{b} not available')
            require((lo >> 24) & 255 == x and (lo >> 32) & 255 == y, f'unexpected FFMA encoding at {pc:x}')
            require(pc + 16 <= size and struct.unpack_from('<QQ', original, start + pc) == (lo, hi), 'cubin/disassembly mismatch')
            lo = (lo & ~(0xffff << 24)) | (a << 24) | (b << 32)
            hi &= ~(0xf << 58)  # Disable operand reuse identically in all variants.
            struct.pack_into('<QQ', binary, start + pc, lo, hi)
            expected.append((dst, a, b, acc))
        target = output / f'ffma-o{offset}.cubin'
        target.write_bytes(binary)
        patched = run('cuobjdump', '--dump-sass', str(target))
        observed = [tuple(map(int, row[1:5])) for row in ffmas(patched)]
        require(observed == expected and not re.search(r'FFMA .*\.reuse', patched), f'o{offset}: disassembly mismatch')
        (output / f'ffma-o{offset}.sass').write_text(patched)
        print(f'o{offset}: verified 64 FFMAs, 4 accumulators, source offsets {offset} and {offset if offset == 1 else 2*offset}, no reuse')


if __name__ == '__main__':
    require(len(sys.argv) == 2 or (len(sys.argv) == 3 and sys.argv[2] == '--clock'),
            'usage: make-ffma-offsets.py OUTPUT_DIR [--clock]')
    main(Path(sys.argv[1]), len(sys.argv) == 3)
