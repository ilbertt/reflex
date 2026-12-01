# RABI v0 program construction

A program contains x86-64 instruction requests and typed references to blocks and regions. The Rust compiler receives only these numbers. It validates their types, generates ModRM/SIB/REX fields and immediates, resolves branches, then publishes an executable image. All addresses below belong to the isolated Zero-App guest.

## Envelope and limits

A stream begins with six bytes, hexadecimal `52 41 42 49 00 00` (RABI magic and little-endian u16 version 0). The payload consists of little-endian u16 symbols. Other versions, odd byte lengths, invalid commands, trailing words and partial instructions are rejected. The maximum payload is 65,536 symbols. The maximum image is 65,536 bytes including the two-byte UD2 guard. The control protocol for installing, observing and editing these streams is documented alongside the persistent kernel.

| Field | Encoding |
| --- | --- |
| Define block | `64, 512+h`, where handle h is 1 through 256 |
| End program | `65`, exactly once after the last block |
| Instruction | Opcode followed by its typed operands |
| Entry | First block, handle 1 |
| Local transfer | Typed block operand `512+h`, resolved to a relative signed 32-bit displacement |
| Frame return | Opcode 37 emits CD 80, preserving EAX and RDI |
| Trap guard | Compiler appends UD2 after the last instruction |

Blocks occur in execution layout order. An empty block is a valid alias for the next instruction or the final guard. Block handles are unique. A branch or call can reference a later block. Undefined handles, duplicate definitions and programs without any instruction fail compilation. Replacing a block retains its handle and position, and the linker recomputes all displacements. Changing the first block requires replacing handle 1. The raw output is an x86-64 frame image (no ELF headers). It requires the frame ABI to execute.

## Operands and numerical vocabulary

Each word consumes exactly one numerical output symbol. `wire.symbols` strips the envelope and reads u16s. `wire.from_symbols` restores it directly. The Rust decoder is the validation authority. `split_blocks` and `replace_block` perform structural indexing for a transaction. The new image must compile and pass the kernel's checks before a swap. No text tokenization, rendering, parsing or external tool call occurs during ABI dispatch.

| Local IDs | Meaning |
| --- | --- |
| 1–44 | Instruction, as defined below |
| 64–65 | Block definition and commit |
| 80–95, 96–111 | 32-bit and 64-bit register, respectively, in architectural order AX, CX, DX, BX, SP, BP, SI, DI, R8…R15 |
| 112, 113, 116 | 32-bit, 64-bit and 8-bit memory operand prefix |
| 114 | Immediate prefix followed by signed integer digits |
| 115 | CL, accepted only as a shift count |
| 128–143 | Memory base register |
| 144–159, 160 | Memory index register or absent index. Register 4 (RSP) is forbidden as an index, R12 is supported |
| 161–164 | Scale 1, 2, 4, 8. An absent index requires scale 1 |
| 256–383 | Last integer digit, value = ID − 256 |
| 384–511 | Continuing digit, value = ID − 384 |
| 513–768 | Block handle 1–256 |
| 801–803 | Predefined region reference for data, frame or ABI page |

Memory = width prefix, base, index/absent, scale, signed displacement digits. Effective address is base + index × scale + sign-extended disp32. Address registers always use their 64-bit values, matching upstream, including its acceptance of 32-bit register spellings inside square brackets. Memory permissions and bounds are checked by the executing guest. The assembler cannot predict arbitrary register values.

An integer in this stream is signed i64, ZigZag transformed, then encoded least-significant seven-bit digit first. The most significant digit must be nonzero for multiple digits. Overflow, unterminated and non-minimal encodings fail. Individual instructions further constrain the width. The three region references resolve to the bases of guest data (0x10100000), frame (0x20400000) and read-only ABI (0x10000000). They can be used as MOV register sources. A reference does not grant writes. Resource creation, state initialization and grantee checks belong to the control ABI.

Reserve a model vocabulary interval of length 804 starting at the first new output row beyond all existing text/special tokens and existing model rows. The pinned release uses base 130560. Call `wire.from_model_ids(rows)` to check the model-ID range, subtract that offset, pack the u16s and supply the version header. Pass the resulting bytes directly to the Rust decoder; no tokenizer is involved. Reserved local IDs, including zero, remain masked. No tokenizer needs to stringify any numerical symbol. A future pointer head can select among the current program's typed block/region bindings. Forward references must allocate the handle before or during generation and bind it before COMMIT. Handle numbers are scoped to one program and remain stable across versions.

## Instructions

`r` is a 32/64-bit register, `m` is a typed memory operand, and `rm` is either. For the arithmetic and move forms below, widths match unless otherwise specified. Memory-to-memory operations are unsupported. Numeric ID is the protocol; mnemonic is for reference.

| ID | Operation and operand forms |
| --- | --- |
| 1 | MOV r, rm / MOV rm, r / MOV rm, immediate / MOV r, region |
| 2–7 | ADD, OR, AND, SUB, XOR, CMP respectively. Each supports r, rm / rm, r / rm, immediate |
| 8 | TEST rm, r or rm, immediate |
| 9 | LEA r, m |
| 10 | IMUL r, rm / r, immediate / r, rm, immediate |
| 11–16 | INC, DEC, NOT, NEG, DIV, IDIV respectively, each with one rm |
| 17–19 | SHL, SHR, SAR rm, imm8 or CL |
| 20–22 | PUSH r64, POP r64, RET |
| 23–24 | JMP block, CALL block |
| 25–36 | JE, JNE, JB, JAE, JBE, JA, JL, JGE, JLE, JG, JS, JNS respectively, each with one block |
| 37–42 | YIELD, NOP, CDQ, CQO, PAUSE, UD2 |
| 43–44 | MOVZX r32, m8 and MOVSXD r64, rm32 |

Immediate MOV to r64 supports all i64 bit patterns. Other 64-bit arithmetic immediates and memory writes use sign-extended imm32. 32-bit operations accept signed i32 or unsigned u32 bit patterns. A short immediate is selected where upstream uses one. Binary code for the published apps matches the upstream microassembler's returned image followed by its out-of-length trap guard. Direct unrestricted host execution is outside the ABI contract.

## Worked example

A numeric client can build the instruction assigning 42 to EAX and yield with symbol IDs `[64, 513, 1, 80, 114, 340, 37, 65]`. Local ID 340 is the sole final ZigZag digit for 42. The compiler yields bytes `b8 2a 00 00 00 cd 80 0f 0b`. This example illustrates construction only. Applications that present a frame should supply the status expected by their runtime.

The migration frontend accepts comments, named blocks, decimal/hex constants, upstream SIB expressions and common jump aliases. It canonicalizes label spelling, maps `jmp exit` to an implicitly declared yield block if that name was never declared, and expands the upstream `exit [code]` pseudo-instruction. Calling the converter alone does not establish that the stream type-checks. The Rust decoder and the behavioral evaluator report those outcomes separately.
