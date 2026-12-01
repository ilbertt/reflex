# Numerical output, grammar and in-process linking

The native model head produces local RABI IDs. A complete sequence starts with a block declaration and ends with COMMIT. The numbers dispatch directly to the v0 wire packer, including its six-byte version header. A preloaded Rust shared library calls the same typed decoder, instruction encoder and relocation code as v0. The Python caller supplies an output buffer of 65,536 bytes. It receives x86-64 code and numerical measurements only. No vocabulary offset is needed for an independent output head. A head embedded in the v0 release vocabulary uses the previously specified offset of 130560 and must subtract it once before local dispatch.

```bash
cd experiments/native_modality_v1
cargo build --locked --release --manifest-path bridge/Cargo.toml
python -m pytest -q tests/test_native_path.py
```

The bridge is built on its deployment host and supports Linux and macOS. To reproduce on a Mac where the linker rejects the active macOS 27 SDK, set `SDKROOT` to an installed SDK supported by that linker. The tested host used `/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk`.

```python
from grammar import Grammar
from native_path import load_bridge, metrics_link
from frame import run_frame

load_bridge()  # trusted initialization before model output
g = Grammar()
words = [64, 513, 6, 80, 80, 37, 65]
for word in words:
    g.push(word)
code, timing = metrics_link(words)
frame = run_frame(code, bytes(64), tick=0, keys=0)
assert g.done and frame.status == 0
```

Use one `Grammar()` per sampled sequence. `allowed()` gives permissible **local** next IDs and `push(int)` consumes one. The convenience `grammar.allowed(prefix)` replays a prefix. The grammar admits all 44 current opcodes and checks operand arity and widths, typed memory addressing, scale/index combinations and sign/width-specific ZigZag digits. Block 1 must be created first. Block definitions are unique. A branch may name any typed block slot and create a pending forward reference. COMMIT requires a complete instruction and resolution of every pending reference. The three predefined regions are legal MOV-register sources. Named task families, grammar templates, expected colors, application states and natural-language prompts are absent from this decoder.

The syntax mask cannot prove termination, memory safety of a computed address, semantic correctness or satisfaction of the final 64 KiB image limit. The Rust linker independently enforces the wire and image limits. Runtime validity and functional success require execution. `Grammar.pointer_kind`, `defined` and `unresolved` expose the current syntactic role and live local-ID bindings for inspecting an optional pointer head.

`metrics_link` reports packing, Rust binary decoding, machine encoding, relocation and total dispatch wall times in nanoseconds. It also reports symbols, wire bytes, machine bytes, blocks and instruction count. The first call may include shared-library loading unless the caller preloads it. These counters omit neural inference and frame execution. The tests patch the tokenizer's decode methods, JSON parsing and serialization, text conversion, assembly, file opens, and subprocess creation to raise during a numerical dispatch and actual Unicorn frame. All saved verification rows are also checked for grammar acceptance and exact machine-byte agreement.

## Persistent installation

`kernel_adapter.kernel(database)` loads the existing v0 kernel in a separate module namespace and binds its CREATE and PATCH compiler hook to the in-process bridge. `kernel_adapter.install(service, words, initial=..., grant=...)` returns the normal v0 status, program handle, version and capability. For later requests, use the v0 binary control packets. The database, validation, authorization, isolation and undo behavior remain those of the v0 implementation. Persistent frame execution uses the v0 bounded worker process. Numeric construction and linking themselves do not spawn that process. The kernel-install test forbids subprocess creation during installation, then runs the application via the normal isolated worker.
