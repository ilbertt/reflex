"""Fixture-scored worker requests through normal session approval and revalidation."""
import sys
from pathlib import Path

from ..session import Session
from ..wire import Machine
from .cycle_check import Fixture


def verify(image, root):
    root.mkdir(exist_ok=False, parents=True)
    with Machine(image, root/"jobs.raw") as guest:
        fixture = Fixture("Manage", "Prepare", "201:", "addition", "literal 4",
                          "literal 7", "2", "Manage", "Run one", "201:")
        session = Session(guest, fixture)
        session.connected = True
        for i, text in enumerate(("Start at 4 and add 7 for 2 steps.", "One step now.")):
            previous = guest.workers(0)
            session.act({"op":"message", "text":text, "id":i+1, "base":0})
            session.thread.join(10)
            snapshot = session.state()
            assert snapshot["temporary"] and snapshot["status"] == "preview"
            assert guest.workers(0) == previous
            approval = {"op":"commit","base":0,"id":i+1}
            session.act(approval)
            session.act(approval)
            a,b = guest.workers(0)
            assert (a.value,a.completed) == (4+i*7,i) and b == previous[1]
        assert guest.restart()["revision"] == 0
        assert all(w.phase=="empty" for w in guest.workers(0))
        assert not fixture.pending
        print("Temporary grants, duplicate approval and cold isolation passed")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Tests require assertions")
    verify(*map(Path,sys.argv[1:]))
