from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mechanics import GOLDEN, ROOT, evaluate, evaluate_pair


@pytest.mark.parametrize("name", sorted(GOLDEN))
def test_reference_and_binary_mechanics(name):
    pair = evaluate_pair(ROOT / "artifacts" / name, GOLDEN[name])
    assert pair["original"]["passed"], pair["original"]
    assert pair["abi"]["passed"], pair["abi"]
    assert pair["trace_agreement"], pair


def test_blank_executable_fails_mechanics():
    # This exits normally and draws nothing. Compilation and execution alone
    # would both pass, but none of the five application contracts are met.
    for oracle in GOLDEN.values():
        outcome = evaluate(bytes.fromhex("31c0cd80"), oracle)
        assert not outcome["passed"]
