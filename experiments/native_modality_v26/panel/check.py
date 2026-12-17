"""Verify the frozen answer keys and reject independently corrupted observations."""
import hashlib
import json
from copy import deepcopy

from .cases import a_cases, b_cases
from .judge import grade, grade_events


def verify() -> str:
    blank, reactive = a_cases(), b_cases()
    assert len(blank) == 24 and len(reactive) == 32
    assert len({c["id"] for c in blank + reactive}) == 56
    effect = reactive[0]["expected"]["effects"]
    assert grade_events(reactive[0], [effect, []])
    assert not grade_events(reactive[0], [[], effect])
    for a, b in zip(reactive[::2], reactive[1::2], strict=True):
        assert a["public"]["events"] == b["public"]["events"]
        assert a["expected"] != b["expected"]
        assert (a["public"]["initial"] == b["public"]["initial"]) != (
            a["public"]["objective"] == b["public"]["objective"]
        )
    for case in blank + reactive:
        correct = case["expected"]
        assert grade(case, correct), case["id"]
        assert not grade(case, dict(correct, extra=0))
        for key in correct:
            wrong = deepcopy(correct)
            if wrong[key]:
                wrong[key].pop()
            else:
                wrong[key].append(0)
            assert not grade(case, wrong), (case["id"], key)
    encoded = json.dumps(blank + reactive, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Verification requires assertions")
    digest = verify()
    assert digest == "127735977bcc6ecc91e1533a3fa3d224f0669e09e01f5454566249cc5fce2b24"
    print(digest)
