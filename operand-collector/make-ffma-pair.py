"""Produce two sm_90a cubins with matched FFMA dependencies and control bits."""

import re
import struct
import subprocess
import sys
from pathlib import Path


def dump(path):
    return subprocess.check_output(["cuobjdump", "--dump-sass", path], text=True)


def require(condition, detail):
    if not condition:
        raise SystemExit(f"FFMA template check failed: {detail}")


def ffmas(sass):
    return re.findall(
        r"/\*([0-9a-f]+)\*/\s+FFMA R(\d+), R(\d+)(?:\.reuse)?, "
        r"R(\d+)(?:\.reuse)?, R(\d+)(?:\.reuse)?\s*;\s*"
        r"/\* 0x([0-9a-f]+) \*/\s*/\* 0x([0-9a-f]+) \*/",
        sass,
    )


def main(source, output):
    sass = dump(source)
    (output / "ffma-template.sass").write_text(sass)
    targets = re.findall(r"^\s*(?:\.target|code for)\s+(sm_\w+)\b", sass, re.MULTILINE)
    require(
        bool(targets) and set(targets) <= {"sm_90", "sm_90a"},
        f"expected Hopper machine code, found {targets or 'no target header'}",
    )
    instructions = ffmas(sass)
    require(
        len(instructions) == 64 and sass.count("FFMA ") == 64,
        "expected 64 register-only FFMAs",
    )
    loads = re.findall(r"LDG\.E\.128 R(\d+),", sass)
    require(
        len(loads) == 1 and sass.count("LDG") == 1,
        "expected one four-register input load",
    )
    base = int(loads[0])
    rows = [
        (int(pc, 16), *map(int, (dst, x, y, acc)), int(lo, 16), int(hi, 16))
        for pc, dst, x, y, acc, lo, hi in instructions
    ]
    first, last = rows[0][0], rows[-1][0]
    # The source inputs are the vector-load quartet. Only FFMA or uniform loop
    # control may occur from that load through the back edge.
    load_pc = int(re.search(r"/\*([0-9a-f]+)\*/\s+LDG\.E\.128", sass)[1], 16)
    instructions_by_pc = {
        int(pc, 16): op.strip()
        for pc, op in re.findall(r"/\*([0-9a-f]+)\*/\s+([^;]+);", sass)
    }
    branches = [
        pc
        for pc, op in instructions_by_pc.items()
        if re.fullmatch(r"@(?:U)?P\d+\s+BRA 0x" + format(first, "x"), op)
    ]
    require(
        len(branches) == 1 and branches[0] > last, "expected one FFMA loop back edge"
    )
    for pc, op in instructions_by_pc.items():
        if load_pc < pc < branches[0] and not op.startswith("FFMA "):
            require(
                not re.search(
                    r"(?<![\w.])R(?:"
                    + "|".join(str(reg) for reg in range(base, base + 4))
                    + r")\b",
                    op,
                ),
                f"input quartet used outside FFMA at {pc:x}: {op}",
            )
            require(
                not re.search(r"\b(?:LD[A-Z]*|ST[A-Z]*|ATOM\w*|BAR\w*)\b", op),
                f"unexpected memory or synchronization instruction at {pc:x}: {op}",
            )

    sections = subprocess.check_output(
        ["readelf", "-SW", source], text=True, stderr=subprocess.PIPE
    )
    section = re.search(
        r"\s\.text\.collector_ffma\s+PROGBITS\s+[0-9a-f]+\s+([0-9a-f]+)\s+([0-9a-f]+)",
        sections,
    )
    require(section is not None, "missing kernel text section")
    offset, size = (int(field, 16) for field in section.groups())
    original = Path(source).read_bytes()
    for layout in ("mixed", "same"):
        binary = bytearray(original)
        expected = []
        for pc, dst, x, y, acc, lo, hi in rows:
            require(
                dst == acc
                and dst not in range(base, base + 4)
                and {x, y} == {base, base + 1},
                f"unexpected dependencies or source registers at {pc:x}",
            )
            require(
                (lo >> 24) & 255 == x and (lo >> 32) & 255 == y,
                f"unexpected source encoding at {pc:x}",
            )
            require(
                pc + 16 <= size
                and struct.unpack_from("<QQ", original, offset + pc) == (lo, hi),
                f"instruction bytes disagree with disassembly at {pc:x}",
            )
            if layout == "same":
                # values.z duplicates values.y; values.w duplicates values.x.
                x = x if x % 2 == acc % 2 else x + (3 if x == base else 1)
                y = y if y % 2 == acc % 2 else y + (3 if y == base else 1)
            lo = (lo & ~(0xFFFF << 24)) | (x << 24) | (y << 32)
            hi &= ~(0xF << 58)  # Operand reuse bits in the Hopper control word.
            struct.pack_into("<QQ", binary, offset + pc, lo, hi)
            expected.append((dst, x, y, acc))
        target = output / f"ffma-{layout}.cubin"
        target.write_bytes(binary)
        patched = dump(target)
        observed = [tuple(map(int, row[1:5])) for row in ffmas(patched)]
        require(
            observed == expected and not re.search(r"FFMA .*\.reuse", patched),
            f"{layout} operands or reuse flags disagree with the intended layout",
        )
        same = sum(x % 2 == y % 2 == acc % 2 for _, x, y, acc in observed)
        require(
            same == (64 if layout == "same" else 0), f"unexpected parity in {layout}"
        )
        (output / f"ffma-{layout}.sass").write_text(patched)
        print(
            f"{layout}: {same}/64 FFMAs with all three source registers of the same parity"
        )


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
