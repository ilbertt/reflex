"""Post-pilot intervention: a separate binary stop head, never used in A/B."""
import json
import sys
import threading
from pathlib import Path

from ..controller import Cycle
from ..decision import Decision, EndOfBudget
from ..service import Scorer
from ..transaction import Ticket
from ..wire import Machine


class Probe(Cycle):
    def ask(self, prompt, menu, *, handoff=False):
        if handoff and self.steps:
            answer = super().ask("Compare the current draft with the request. Are all requested changes now present?",
                                 [(0,"No. Choose another operation."), (1,"Yes. Finish and request approval.")])
            if answer == 1:
                return 92
        return super().ask(prompt, menu, handoff=handoff)


def verify(elf, port, dest):
    dest.mkdir(parents=True, exist_ok=False)
    record = {"scope":"post-pilot binary finish intervention", "trace":[]}
    remote = Scorer(port)
    with Machine(elf, dest/"probe.raw") as guest:
        policy = Decision(remote, threading.Event(), trace=record["trace"])
        cycle = Probe(guest, policy, "Allocate one integer memory cell, write 47 into it, then finish.", Ticket(0,902))
        try:
            result = cycle.run()
            record["disposition"] = result.disposition
            if cycle.draft.open and all(row[0] in (26,27,28,29) for row in cycle.draft.actions):
                cycle.draft.commit()
        except (ValueError, EndOfBudget, OSError) as exc:
            record["error"] = type(exc).__name__
        finally:
            remote.cancel()
            cycle.draft.abort()
            record["restored"] = guest.restart()["cells"]
            record["success"] = [c["value"] for c in record["restored"]] == [47]
            (dest/"probe.json").write_text(json.dumps(record,allow_nan=False)+"\n")
            print("Intervention", record["success"], record.get("error"))


if __name__ == "__main__":
    verify(Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]))
