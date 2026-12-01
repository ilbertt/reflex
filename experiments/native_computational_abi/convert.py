"""Offline Zero-App .uasm migration frontend. Never imported by the encoder."""
import argparse
import re
from pathlib import Path

import wire

REGISTERS = {}
for size, names in [(32, "eax ecx edx ebx esp ebp esi edi"),
                    (64, "rax rcx rdx rbx rsp rbp rsi rdi")]:
    for index, name in enumerate(names.split() + [f"r{i}{'d' if size == 32 else ''}" for i in range(8, 16)]):
        REGISTERS[name] = (size, index)

ALIASES = {"jz": "je", "jnz": "jne", "jc": "jb", "jnc": "jae"}
BRANCHES = set(wire.NAMES[22:36])
REGIONS = {0x10100000: 1, 0x20400000: 2, 0x10000000: 3}
IDENT = r"[a-z_][a-z_0-9]*"


def number(value):
    return int(value, 16 if value.lstrip("+-").startswith("0x") else 10)


def memory(body, width):
    parts = re.findall(r"[+-]?[^+-]+", body)
    if not parts or "".join(parts) != body:
        raise ValueError("invalid memory expression")
    base = index = None
    scale = 1
    disp = 0
    for term in parts:
        term = term.removeprefix("+")
        reg, star, multiplier = term.partition("*")
        if reg in REGISTERS:
            if not star and base is None:
                base = REGISTERS[reg][1]
            elif index is None:
                index = REGISTERS[reg][1]
                scale = number(multiplier) if star else 1
                if scale not in (1, 2, 4, 8) or index == 4:
                    raise ValueError("invalid SIB index or scale")
            else:
                raise ValueError("too many address registers")
        else:
            disp += number(term)
    if base is None or not -(1 << 31) <= disp < (1 << 31):
        raise ValueError("memory requires base and signed disp32")
    return [{8: wire.MEM8, 32: wire.MEM32, 64: wire.MEM64}[width],
            wire.BASE + base, wire.NONE if index is None else wire.INDEX + index,
            wire.SCALE + (1, 2, 4, 8).index(scale), *wire.integer(disp)]


def operands(mnemonic, fields, labels):
    inferred = next((REGISTERS[f][0] for f in fields if f in REGISTERS), 32)
    result = []
    for i, field in enumerate(fields):
        mem = re.fullmatch(r"(?:(byte|dword|qword)\s*)?\[([^\]]+)\]", field)
        if mem:
            width = {"byte": 8, "dword": 32, "qword": 64}.get(mem[1], inferred)
            result += memory(mem[2].replace(" ", ""), width)
        elif field in REGISTERS:
            width, index = REGISTERS[field]
            result.append((wire.REG64 if width == 64 else wire.REG32) + index)
        elif field == "cl":
            result.append(wire.CL)
        elif mnemonic in BRANCHES:
            if field not in labels:
                raise ValueError(f"unknown label {field}")
            result.append(wire.HANDLE + labels[field])
        else:
            value = number(field)
            if mnemonic == "mov" and i == 1 and fields[0] in REGISTERS and value in REGIONS:
                result.append(wire.REGION + REGIONS[value])
            else:
                result.extend([wire.IMM, *wire.integer(value)])
    return result


def convert(source):
    lines, labels = [], {}
    for line_no, raw in enumerate(source.splitlines(), 1):
        line = raw.partition(";")[0].strip().lower()
        if ":" in line:
            label, line = (s.strip() for s in line.split(":", 1))
            if not re.fullmatch(IDENT, label) or label in labels:
                raise ValueError(f"line {line_no}: invalid or duplicate label")
            labels[label] = len(labels) + 2
            lines.append((line_no, None, [label]))
        if line:
            parts = line.split(None, 1)
            name = ALIASES.get(parts[0], parts[0])
            fields = [s.strip() for s in parts[1].split(",")] if len(parts) == 2 else []
            lines.append((line_no, name, fields))
    if "exit" not in labels and any(name in BRANCHES and fields == ["exit"] for _, name, fields in lines):
        labels["exit"] = len(labels) + 2
        lines += [(0, None, ["exit"]), (0, "yield", [])]
    if len(labels) + 1 > wire.MAX_BLOCK:
        raise ValueError("block quota exceeded")
    words = [wire.BLOCK, wire.HANDLE + 1]
    for line_no, name, fields in lines:
        try:
            if name is None:
                words.extend([wire.BLOCK, wire.HANDLE + labels[fields[0]]])
            elif name == "int" and fields and number(fields[0]) == 128 and len(fields) == 1:
                words.append(wire.OPS["yield"])
            elif name == "exit" and len(fields) <= 1:
                if fields:
                    words += [wire.OPS["mov"], wire.REG32 + 7, wire.IMM, *wire.integer(number(fields[0]))]
                else:
                    words += [wire.OPS["xor"], wire.REG32 + 7, wire.REG32 + 7]
                words += [wire.OPS["xor"], wire.REG32, wire.REG32, wire.OPS["yield"]]
            else:
                words += [wire.OPS[name], *operands(name, fields, labels)]
        except (ValueError, KeyError) as error:
            raise ValueError(f"line {line_no}: {error}") from error
    return wire.from_symbols(words + [wire.COMMIT])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_bytes(convert(args.source.read_text()))
