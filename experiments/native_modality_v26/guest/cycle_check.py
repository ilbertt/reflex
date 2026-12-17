"""Fixture scores, real COM2 and disk. These runs are never neural evidence."""
import json
import sys
from pathlib import Path
from threading import Event as Signal

from ..controller import Cycle
from ..decision import Decision
from ..events import Event, Wake, react
from ..transaction import Ticket
from ..wire import Machine


class Fixture:
    def __init__(self, *labels):
        self.pending = list(labels)

    def choose(self, messages, choices, cancelled):
        label = self.pending.pop(0)
        matches = [i for i, choice in enumerate(choices) if choice.startswith(label)]
        if len(matches) != 1:
            raise AssertionError((label, choices))
        return {"scores": [7 if i == matches[0] else -4 for i in range(len(choices))]}


def verify(elf: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=False)
    trace = []
    with Machine(elf, out/"fixture.raw", 202612) as guest:
        def turn(text, *labels):
            provider = Fixture(*labels)
            decision = Decision(provider, Signal(), trace=trace)
            revision = guest.state()["revision"]
            cycle = Cycle(guest, decision, text, Ticket(revision, revision+9001))
            result = cycle.run()
            assert not provider.pending, provider.pending
            if result.disposition == "preview":
                cycle.draft.commit()
            return result

        assert turn("What can you do?", "Answer").disposition == "answer"
        assert turn("Keep it for me.", "Ask for").disposition == "clarify"
        assert turn("No changes.", "Abstain").disposition == "abstain"
        assert turn("Wait for a timer.", "Wait", "timer").wake == 8
        assert guest.state()["revision"] == 0
        turn("Remember wind 37.", "Define", "wind", "signed", "Insert", "37", "Finish")
        assert guest.restart()["rows"] == [[37]]
        out1 = turn("Read my measurement.", "Retrieve", "Record 1", "Finish")
        assert out1.displays == [{"id": -1, "record": [37]}]
        out2 = turn("Multiply it by 3.", "Compute", "multiplication", "record 1", "literal 3",
                    "Display", "temporary", "Finish")
        assert out2.displays == [{"value": 111}] and guest.state()["revision"] == 1
        turn("Save Triple as wind times 3, on append.", "Construct", "last", "multiplication",
             "record field", "wind", "integer literal", "3", "Triple", "Set its trigger",
             "10:", "on append", "Change its display", "10:", "show", "Finish")
        turn("On resource change, run worker 202.", "Subscribe", "free position 1", "resource", "Finish")
        assert guest.restart()["functions"][0]["name"] == "Triple"
        guest.immediate([32, 3, 0, 202, 7, 44, -7, 1])
        d = Decision(Fixture("dispatch", "Worker 202"), Signal(), remaining=8, trace=trace)
        react(guest, d, 401, Event(Wake.RESOURCE, 1), 1, "idle")
        assert guest.workers(3)[1].value == 37
        d = Decision(Fixture("Notify", "37"), Signal(), remaining=8, trace=trace)
        assert react(guest, d, 401, Event(Wake.RESOURCE, 1), 1, "idle").value == 37
        del d
        assert guest.request([6, 3, 0, -13])["result"] == -39
        assert guest.restart()["functions"][0]["result"] == -39
    (out/"fixture.json").write_text(json.dumps({"provider": "fixture", "trace": trace})+"\n")
    print("Fixture cycle complete; calls:", sum(t["kind"] == "decision" for t in trace))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Tests require assertions")
    verify(Path(sys.argv[1]), Path(sys.argv[2]))
