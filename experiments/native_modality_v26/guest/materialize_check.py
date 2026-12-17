"""Positive, negative and adaptation tests. The graph source here is human."""
import json
import sys
import threading
from pathlib import Path

from ...native_modality_v25.guest.smoke import graph
from ..materialize import CHANGED, HELD, Rejected, TASKS, disconnected, setup, verify_and_install
from ..transaction import Draft, Ticket
from ..wire import Machine


def verify(image, out):
    out.mkdir(parents=True, exist_ok=False)
    with Machine(image, out/"demo.raw") as machine:
        setup(machine)
        first = machine.request([6, 1, 0, 13])

        def candidate(nodes):
            state = machine.state()
            draft = Draft(machine, Ticket(state["revision"], 903), threading.Event())
            for row in [*graph(22, 0, *nodes), [15, 22, 1, 1]]:
                draft.stage(row)
            return draft

        _, reference, _, changed = TASKS[0]
        try:
            verify_and_install(candidate([(2,20)]), first, reference)
        except Rejected as err:
            assert str(err) == "Candidate mismatch" and machine.state() == first
        else:
            raise AssertionError("A constant mimicking one training point passed")
        install = verify_and_install(candidate([(1,1001), (2,7), (7,0)]), first, reference)
        before = disconnected(machine, HELD, reference, install["functions"][0]["result"])
        current = machine.state()
        update = verify_and_install(candidate([(1,1001), (2,11), (8,0)]), current, changed)
        after = disconnected(machine, CHANGED, changed, update["functions"][0]["result"])
        for trial in (before,after):
            assert trial["cold_equal"] and trial["sentinel"]
            assert trial["matches"] == len(trial["inputs"]) > trial["replay_correct"]
        (out/"check.json").write_text(json.dumps(
            {"authority":"human graph fixture", "before":before, "after":after})+"\n")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Tests require assertions")
    verify(Path(sys.argv[1]), Path(sys.argv[2]))
