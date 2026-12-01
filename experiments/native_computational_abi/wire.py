"""Numerical RABI v0 program construction. No text decoder or assembler."""
import struct

MAGIC = b"RABI\x00\x00"
BLOCK, COMMIT = 64, 65
REG32, REG64 = 80, 96
MEM32, MEM64, IMM, CL, MEM8 = 112, 113, 114, 115, 116
BASE, INDEX, NONE, SCALE = 128, 144, 160, 161
LAST, MORE = 256, 384
HANDLE, REGION = 512, 800
VOCAB_SIZE = 804
MODEL_OFFSET = 130560
MAX_WORDS, MAX_BLOCK = 65536, 256
NAMES = ("mov add or and sub xor cmp test lea imul inc dec not neg div idiv "
         "shl shr sar push pop ret jmp call je jne jb jae jbe ja jl jge jle jg "
         "js jns yield nop cdq cqo pause ud2 movzx movsxd").split()
OPS = {name: index for index, name in enumerate(NAMES, 1)}


def integer(value):
    """Signed 64-bit ZigZag, seven payload bits per numerical symbol."""
    if not -(1 << 63) <= value < (1 << 63):
        raise ValueError("constant exceeds i64")
    value = (value << 1) ^ (value >> 63)
    words = []
    while value >= 128:
        words.append(MORE + (value & 127))
        value >>= 7
    return words + [LAST + value]


def pack(words):
    return struct.pack(f"<{len(words)}H", *words)


def symbols(stream):
    if (not stream.startswith(MAGIC) or (len(stream) - len(MAGIC)) % 2
            or len(stream) > len(MAGIC) + 2 * MAX_WORDS):
        raise ValueError("invalid RABI header or length")
    return [word for (word,) in struct.iter_unpack("<H", stream[len(MAGIC):])]


def from_symbols(words):
    if len(words) > MAX_WORDS or any(not 0 <= word < VOCAB_SIZE for word in words):
        raise ValueError("symbol stream exceeds RABI limits")
    return MAGIC + pack(words)


def model_ids(stream):
    """Expand a validated stream into reserved model vocabulary rows."""
    return [MODEL_OFFSET + word for word in symbols(stream)]


def from_model_ids(ids):
    """Dispatch numerical model output to Rust's wire format without a tokenizer."""
    if len(ids) > MAX_WORDS:
        raise ValueError("model output exceeds RABI limits")
    return from_symbols([row - MODEL_OFFSET for row in ids])


def split_blocks(stream):
    """Index whole block records by stable handle. Rust performs full validation."""
    words = symbols(stream)
    if not words or words[0] != BLOCK or words[-1] != COMMIT or COMMIT in words[:-1]:
        raise ValueError("invalid program envelope")
    starts = [i for i, word in enumerate(words) if word == BLOCK]
    result = {}
    for start, end in zip(starts, starts[1:] + [len(words) - 1]):
        if start + 1 >= end:
            raise ValueError("missing block handle")
        handle = words[start + 1] - HANDLE
        if handle in result or not 1 <= handle <= MAX_BLOCK:
            raise ValueError("duplicate or invalid block handle")
        result[handle] = pack(words[start:end])
    if next(iter(result)) != 1:
        raise ValueError("entry block must be first and have handle 1")
    return result


def replace_block(stream, handle, whole_block_bytes):
    blocks = split_blocks(stream)
    if handle not in blocks or whole_block_bytes[:4] != pack([BLOCK, HANDLE + handle]):
        raise ValueError("invalid replacement handle")
    blocks[handle] = whole_block_bytes
    new = MAGIC + b"".join(blocks.values()) + pack([COMMIT])
    if list(split_blocks(new)) != list(blocks):
        raise ValueError("replacement changed block directory")
    return new
