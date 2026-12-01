"""Optional whole-VM checks, including the independent guest resource watchdog."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import wire

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not shutil.which("qemu-system-x86_64"), reason="requires x86 QEMU")


def observe(stream, tape):
    p = subprocess.run([sys.executable, ROOT / "reference/guest/run.py", stream, "--keys", tape],
                       check=True, capture_output=True, timeout=30)
    return json.loads(p.stdout)["frames"]


def test_linked_tape_matches_published_os():
    tape = "0202100400010802"
    records = observe(ROOT / "artifacts/arkanoid/program.rabi", tape)
    reference = json.loads((ROOT / "results/qemu_golden.json").read_text())
    expected = reference["applications"]["arkanoid"]["tapes"]["active"]["os"]["fields"]
    assert len(records) == int(expected["frames"])
    assert all(r["reason"] == r["status"] == 0 for r in records)
    assert records[0]["pixel_hash"] == expected["h0"]
    assert records[-1]["pixel_hash"] == expected["hlast"]


@pytest.mark.parametrize(("ops", "expected_reason", "vector"), [
    ([wire.OPS["ud2"]], 1, 6),
    ([wire.OPS["jmp"], wire.HANDLE + 1], 2, None),
])
def test_fault_and_watchdog_stop_guest(tmp_path, ops, expected_reason, vector):
    stream = tmp_path / "program.rabi"
    stream.write_bytes(wire.from_symbols([wire.BLOCK, wire.HANDLE + 1, *ops, wire.COMMIT]))
    records = observe(stream, "0000")
    assert len(records) == 1
    assert records[0]["reason"] == expected_reason
    if vector is not None:
        assert records[0]["vector"] == vector
