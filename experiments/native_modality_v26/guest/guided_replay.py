"""Verify the guided film's committed numerical packets without loading weights."""
import json
import sys
import threading
from pathlib import Path

from ..controller import compact
from ..paired import checked
from ..transaction import Draft, Ticket
from ..wire import Machine


def verify(image, evidence, out):
    source = json.loads(checked(evidence/"guided-recording.json").read_bytes())
    stages, trace = source["stages"], source["trace"]
    stopped = next(s for s in stages if s["name"] == "scorer stopped")
    if (source["errors"] or not source["cold_equal"] or stages[-1]["connected"]
            or stopped["state"] != stages[-1]["state"]
            or any(t["kind"] == "decision" for t in trace[stopped["trace_length"]:])):
        raise ValueError("Invalid disconnection receipt")
    out.mkdir(exist_ok=False, parents=True)
    receipts, pending = [], []
    with Machine(image,out/"guided.raw",202612) as guest:
        state = guest.state()
        if compact(state) != stages[0]["state"]:
            raise ValueError("Unexpected initial state")
        for event in trace:
            if event["kind"] == "decision":
                scores = event["probabilities"]
                if event["selected"] != event["alternatives"][scores.index(max(scores))]:
                    raise ValueError("Wrong recorded choice")
            elif event["kind"] == "guest":
                pending.append(event["action"])
            elif event["kind"] == "rejected":
                pending.clear()
            elif event["kind"] == "validation" and "receipt" in event:
                ticket = Ticket(state["revision"],event["receipt"])
                draft = Draft(guest,ticket,threading.Event())
                for packet in pending:
                    draft.stage(packet)
                state = draft.commit()
                visible = next(s["state"] for s in stages if s["state"]["revision"] == event["revision"])
                if not ticket.matches(state) or compact(state) != visible:
                    raise ValueError("Replayed committed state differs")
                receipts.append(state["revision"])
                pending.clear()
        if pending or compact(guest.restart()) != stopped["state"]:
            raise ValueError("Cold readback mismatch")
        # A separate diagnostic, not part of the movie or a corrected graph.
        fn, = state["functions"]
        replay = guest.request([7,state["revision"],0,fn["id"]])
        result = replay["functions"][0]["result"]
        if result != fn["result"] or guest.restart() != replay:
            raise ValueError("Offline invocation mismatch")
        print(json.dumps(dict(receipts=receipts, memory=state["cells"], records=len(state["rows"]),
                              objectives=len(state["objectives"]), name=fn["name"], offline_result=result,
                              calls=0, cold_equal=True),sort_keys=True))


if __name__ == "__main__":
    verify(*map(Path,sys.argv[1:]))
