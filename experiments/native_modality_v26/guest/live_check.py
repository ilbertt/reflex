"""Recurrent numerical handoff: a real scorer, two actual guest workers."""
import json
import sys
import threading
from pathlib import Path

from ..controller import Cycle
from ..decision import Decision
from ..events import Event, Wake, react
from ..service import Scorer
from ..transaction import Draft, Ticket
from ..wire import Machine


def verify(elf, out, port):
    out.mkdir(exist_ok=False, parents=True)
    provider = Scorer(port)
    trace = []
    result = {"events": [], "trace":trace}
    try:
        with Machine(elf, out/"demo.raw") as machine:
            # Setup is explicit, never scored as neural objective creation.
            draft = Draft(machine, Ticket(0, 991), threading.Event())
            text = "On each timer give one execution quantum to worker 202. Leave worker 201 alone."
            draft.stage([38,401,8,*text.encode()])
            draft.commit()
            for h in (201,202):
                machine.immediate([32,1,0,h,7,5,4,2])
            for tick in (1,2):
                decision = Decision(provider, threading.Event(), remaining=8, trace=trace)
                action = react(machine,decision,401,Event(Wake.TIMER,tick),1,"idle")
                jobs = machine.workers(1)
                result["events"].append({"tick":tick,"operation":action.op,"target":action.handle,
                                         "values":[j.value for j in jobs],"phases":[j.phase for j in jobs]})
            result["reactive_success"] = all(
                item["values"] == [5,5+4*item["tick"]] and item["target"] == 202
                for item in result["events"])
            result["direct_begin"] = len(trace)
            cycle = Cycle(machine, Decision(provider,threading.Event(),trace=trace),
                          "Allocate one integer memory cell, write 47 into it, then finish.",
                          Ticket(1,992))
            final = cycle.run()
            result.update(disposition=final.disposition, choices=cycle.draft.actions,
                          candidate=cycle.state["cells"])
            if cycle.draft.open:
                # Automatic consent only on the synthetic disk and within the cell grant.
                if all(row[0] in (26,27,28,29) for row in cycle.draft.actions):
                    cycle.draft.commit()
                else:
                    cycle.draft.abort()
            provider.cancel()
            restored = machine.restart()
            result["restored"] = restored["cells"]
            result["direct_success"] = [c["value"] for c in restored["cells"]] == [47]
    finally:
        provider.cancel()
        (out/"live.json").write_text(json.dumps(result,allow_nan=False)+"\n")
        print("live check", result["events"], result.get("direct_success"))


if __name__ == "__main__":
    verify(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
