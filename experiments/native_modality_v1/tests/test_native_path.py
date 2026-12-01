import builtins
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import grammar
import native_path
import wire


def consume(words):
    g = grammar.Grammar()
    for symbol in words:
        assert symbol in g.allowed()
        g.push(symbol)
    return g


def test_offline_programs_roundtrip():
    for artifact in sorted((native_path.V0 / "artifacts").glob("*/program.rabi")):
        words = wire.symbols(artifact.read_bytes())
        assert consume(words).done
        assert native_path.link(words) == artifact.with_name("program.bin").read_bytes()


def test_all_verified_splits_reproduce_saved_machine_images():
    rows = (HERE / "dataset/verified.jsonl").read_text().splitlines()
    assert rows
    for line in rows:
        row = json.loads(line)
        words = row["native"]
        assert consume(words).done
        assert native_path.link(words) == bytes.fromhex(row["code_hex"])


def test_dynamic_block_bindings_and_regions():
    state = consume([64, 513, 23, 688])
    assert state.unresolved == {688}
    assert 65 not in state.allowed()
    state.push(64)
    assert state.pointer_kind == "block_definition"
    assert 513 not in state.allowed()
    state.push(688)
    assert state.unresolved == set()
    state.push(23)
    assert state.pointer_kind == "block_reference"
    state.push(513)
    assert 65 in state.allowed()
    state.push(1)
    state.push(101)
    assert state.pointer_kind == "region_or_other_operand"
    assert set((801, 802, 803)).issubset(state.allowed())
    state.push(802)
    state.push(65)
    assert state.done and not state.allowed()


@pytest.mark.parametrize(("prefix", "value", "valid"), [
    ([1, 96, 114], -(1 << 63), True),
    ([1, 96, 114], (1 << 63)-1, True),
    ([1, 80, 114], (1 << 32)-1, True),
    ([1, 80, 114], 1 << 32, False),
    ([1, 80, 114], -(1 << 31)-1, False),
    ([2, 96, 114], (1 << 31)-1, True),
    ([2, 96, 114], 1 << 31, False),
    ([17, 80, 114], 255, True),
    ([17, 80, 114], 256, False),
    ([17, 80, 114], -1, False),
    ([11, 112, 128, 160, 161], -(1 << 31), True),
    ([11, 112, 128, 160, 161], 1 << 31, False),
])
def test_numeric_bounds_agree_with_rust(prefix, value, valid):
    words = [64,513,*prefix,*wire.integer(value),65]
    if valid:
        assert consume(words).done
        assert native_path.link(words)
    else:
        with pytest.raises(ValueError):
            g = grammar.Grammar()
            for w in words:
                g.push(w)
        with pytest.raises(ValueError):
            native_path.link(words)


@pytest.mark.parametrize(("prefix", "invalid"), [
    ([], 1), ([64], 514), ([64, 513], 65), ([64,513,10,80,81,114,384], 256),
    ([64,513,1,80], 96), ([64,513,1,112,128], 148),
    ([64,513,1,112,128,160], 162), ([64,513,1,112,128,160,161,256], 112),
    ([64,513,23], 801), ([64,513,37,65], 1),
])
def test_invalid_prefix_does_not_mutate(prefix, invalid):
    g = consume(prefix)
    assert grammar.allowed(prefix) == g.allowed()
    choices = g.allowed()
    with pytest.raises(ValueError):
        g.push(invalid)
    assert choices == g.allowed()


def test_numeric_dispatch_and_execution_without_text_or_io(monkeypatch):
    import convert
    import reference
    from frame import run_frame
    from tokenizers import Tokenizer

    native_path.load_bridge()
    # MOV [r15],0x1234; XOR eax,eax; YIELD. No prompt or text converter exists in this path.
    words = [64,513,1,112,143,160,161,256,114,*wire.integer(0x1234),6,80,80,37,65]
    def forbidden(*args, **kwargs):
        raise AssertionError("text conversion, process creation or file I/O during numeric dispatch")
    for obj, names in [
        (Tokenizer, ("decode", "decode_batch")),
        (convert, ("convert",)), (reference, ("assemble", "assemble_measured")),
        (json, ("dump", "dumps", "load", "loads")), (subprocess, ("run", "Popen")),
        (os, ("system", "open", "popen")), (builtins, ("open",)), (io, ("open",)),
        (Path, ("read_text", "read_bytes", "write_text", "write_bytes")),
    ]:
        for name in names:
            monkeypatch.setattr(obj, name, forbidden)
    assert consume(words).done
    code, obs = native_path.metrics_link(words)
    assert code == bytes.fromhex("41c7073412000031c0cd800f0b")
    assert obs["symbols"] == len(words)
    assert obs["instructions"] == 3 and obs["blocks"] == 1
    assert obs["wire_bytes"] == 6 + 2*len(words) and obs["code_bytes"] == len(code)
    assert obs["dispatch_ns"] >= obs["pack_ns"] + obs["decode_ns"] + obs["encode_ns"] + obs["link_ns"]
    result = run_frame(code, bytes(64), 0, 0)
    assert result.status == 0 and result.pixels[:4] == b"\x34\x12\0\0"


def test_persistent_kernel_installs_without_encoder_process(tmp_path, monkeypatch):
    import kernel_adapter as adapter
    import kernel as original
    service = adapter.kernel(tmp_path / "programs.sqlite")
    assert original._encode is not adapter._encode
    def no_process(*args, **kwargs):
        raise AssertionError("spawned a textual encoder during numeric installation")
    with monkeypatch.context() as m:
        m.setattr(subprocess, "Popen", no_process)
        reply = adapter.install(service, [64,513,6,80,80,37,65], arena=64)
        assert reply.status == 0 and reply.program > 0
        assert adapter.install(service, [64,513,0,65]).status == 1
    packet = original.command(original.Op.STEP, reply.program, reply.body, reply.version, b"\0")
    assert original.Reply.unpack(service.dispatch(packet)).status == 0
