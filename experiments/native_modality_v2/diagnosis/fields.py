"""Classify numerical RABI IDs in the context of an already matched prefix."""
from pathlib import Path
import sys

V1 = Path(__file__).resolve().parents[2] / "native_modality_v1"
sys.path.insert(0, str(V1))
from grammar import FORMS, Grammar


def field(words, index):
    if index >= len(words):
        return "missing"
    word = words[index]
    if word in FORMS:
        return "operation"
    if word == 64:
        return "block"
    if word == 65:
        return "commit"
    if 80 <= word < 112 or word == 115:
        return "register"
    if word in (112, 113, 116):
        return "memory_width"
    if word == 114:
        return "immediate_marker"
    if 128 <= word < 144:
        return "address_base"
    if 144 <= word <= 160:
        return "address_index"
    if 161 <= word <= 164:
        return "address_scale"
    if 256 <= word < 512:
        start = index
        while start and 384 <= words[start-1] < 512:
            start -= 1
        return "immediate_digit" if start and words[start-1] == 114 else "displacement_digit"
    if 513 <= word <= 768:
        return "block_definition" if index and words[index-1] == 64 else "branch_reference"
    if word in (801, 802, 803):
        return "region"
    return "invalid"


def first_difference(target, generated):
    for i, (gold, actual) in enumerate(zip(target, generated)):
        if gold != actual:
            return i
    return None if len(target) == len(generated) else min(len(target), len(generated))


def compatible(gold, actual, i):
    """Keep operand width, integer continuation, instruction form and handle scope."""
    expected, observed = field(gold, i), field(actual, i)
    if expected != observed or expected in {"missing", "commit", "block", "block_definition", "invalid"}:
        return False
    if expected == "operation":
        return FORMS[gold[i]] == FORMS[actual[i]]
    if expected == "register":
        return gold[i] // 16 == actual[i] // 16 and 115 not in (actual[i], gold[i])
    if expected.endswith("_digit"):
        return (gold[i] < 384) == (actual[i] < 384)
    if expected == "branch_reference":
        # The model's own directory must contain the target of the repaired branch.
        return any(actual[j-1] == 64 and actual[j] == gold[i] for j in range(1, len(actual)))
    return expected in {"address_base", "address_index", "address_scale", "region"}


def legal_trace(words):
    state = Grammar()
    try:
        for word in words:
            state.push(word)
    except ValueError:
        return False
    return state.done
