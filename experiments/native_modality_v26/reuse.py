"""Recreate successful guest graphs from recorded packets; compare scoped one-shot arithmetic."""
import json
import math
import sys
import threading
import time
from pathlib import Path

from .controller import Cycle
from .decision import Decision
from .materialize import TASKS, disconnected, setup, verify_and_install
from .paired import records
from .service import Scorer
from .transaction import Draft, Ticket
from .wire import Machine

FRESH = (-31, 23, -2, 7, -199, 99, -46340)


def install(guest, trial, reference):
    setup(guest)
    state = guest.request([6,1,0,13])
    draft = Draft(guest,Ticket(2,970),threading.Event())
    for event in trial["trace"]:
        if event["kind"] == "guest":
            draft.stage(event["action"])
    if draft.current()["functions"] != [trial["candidate"]]:
        raise ValueError("Archived graph differs from guest packet replay")
    saved = verify_and_install(draft,state,reference)
    return saved["functions"][0]["result"]


def immediate(guest, provider, goal, x):
    trace = []
    before = guest.state()
    start = time.perf_counter()
    view = guest.request([6,before["revision"],0,x])
    policy = Decision(provider,threading.Event(),trace=trace)
    record = {"input":x,"trace":trace}
    try:
        cycle = Cycle(guest,policy,f"Compute {goal}.",Ticket(view["revision"],912))
        cycle.compute()
        record["value"], = cycle.results
    except (ValueError,RuntimeError,OSError) as exc:
        record["error"] = type(exc).__name__
    record["wall_ms"] = 1000*(time.perf_counter()-start)
    record["calls"] = sum(t["kind"] == "decision" for t in trace)
    if guest.state() != view:
        raise ValueError("Immediate computation changed durable state")
    return record


def run(image, evidence, out, port=None):
    out.mkdir(exist_ok=False, parents=True)
    trials = records(evidence/"boat-linked.tgz","linked/")
    for key in ("1","2"):
        trial = trials[key]["initial"]
        if not trial["passed"] or not trial["installed"]:
            raise ValueError("Missing linked probe")
        goal, reference, _, _ = TASKS[int(key)]
        result = {"case":int(key),"construction_ms":trial["construction_ms"]}
        with Machine(image,out/(key+".raw")) as guest:
            last = install(guest,trial,reference)
            check = disconnected(guest,FRESH,reference,last)
            if not check["cold_equal"] or not check["sentinel"] or check["matches"] != len(FRESH):
                raise ValueError("New inputs failed after restoration")
            result["offline"] = check
        if port is not None:
            provider = Scorer(port)
            try:
                with Machine(image,out/(key+"-immediate.raw")) as guest:
                    setup(guest)
                    guest.request([6,1,0,13])
                    steps = result["immediate"] = []
                    for x in FRESH:
                        steps.append(immediate(guest,provider,goal,x))
                hits = sum(s.get("value") == reference(s["input"]) for s in steps)
                result.update(matches=hits, calls=sum(s["calls"] for s in steps), break_even=None)
                if hits == len(FRESH):
                    saving = (sum(s["wall_ms"] for s in steps)-sum(check["wall_ms"]))/hits
                    if saving > 0:
                        result["break_even"] = math.ceil(trial["construction_ms"]/saving)
            finally:
                provider.cancel()
                (out/(key+".json")).write_text(json.dumps(result,allow_nan=False)+"\n")
        else:
            (out/(key+".json")).write_text(json.dumps(result,allow_nan=False)+"\n")
        print("Replayed",key,check["outputs"],result.get("matches"),result.get("calls"),
              result.get("break_even"),flush=True)


if __name__ == "__main__":
    run(*map(Path,sys.argv[1:4]), int(sys.argv[4]) if len(sys.argv)>4 else None)
