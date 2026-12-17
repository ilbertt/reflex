"""Fixture-only tests of admission and rejection in the scoped graph probe."""
import sys
from pathlib import Path

from ..graph_probe import attempt
from ..materialize import Rejected, TASKS, setup
from ..wire import Machine
from .cycle_check import Fixture


class Labels(Fixture):
    def cancel(self):
        if self.pending:
            raise AssertionError(self.pending)


def verify(image, out):
    out.mkdir(exist_ok=False, parents=True)
    goal, oracle, change, next_oracle = TASKS[0]
    with Machine(image, out/"editor.raw") as guest:
        setup(guest)
        before = guest.request([6,1,0,13])
        negative = Labels("Define", "last", "integer literal", "7", "Reading", "on each")
        try:
            attempt(guest,negative,goal.replace("seven","7"),oracle,False,{})
        except Rejected as error:
            assert str(error) == "Candidate mismatch" and guest.state() == before
        else:
            raise AssertionError("Wrong result admitted")
        for edit in (False,True):
            task = (change if edit else goal).replace("seven","7").replace("eleven","11")
            labels = (["Replace", "10:"] if edit else ["Define"])
            labels.extend(["last", "subtraction" if edit else "addition", "record field", "input",
                           "integer literal", "11" if edit else "7"])
            if not edit:
                labels.append("Reading")
            row = {}
            attempt(guest,Labels(*labels,"on each"),task,next_oracle if edit else oracle,edit,row)
            assert row["passed"] and row["disconnected"]["calls"] == 0
        print("Scoped editor rejection, installation, replacement and cold execution passed")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    verify(*map(Path,sys.argv[1:]))
