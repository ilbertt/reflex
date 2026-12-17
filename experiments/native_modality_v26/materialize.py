"""D runner. Reference functions are host-side tests, not available to the policy."""
import argparse
import json
import math
import threading
import time
from pathlib import Path

from ..native_modality_v25.wire import ascii_words
from .controller import Cycle
from .decision import Decision
from .service import Scorer
from .transaction import Draft, Ticket
from .wire import Machine

TASKS = (
    ("a reading seven above the latest input", lambda x: x+7,
     "a reading eleven below the latest input", lambda x: x-11),
    ("the magnitude of the latest input", abs,
     "the negative magnitude of the latest input", lambda x: -abs(x)),
    ("the square of the latest input", lambda x: x*x,
     "twice the square of the latest input", lambda x: 2*x*x),
)
PROBES = (0, -1, 21, 21, -213, 32767)
HELD = (-32768, 6, 2, -174, 0, 463, -13)
CHANGED = (-22, -9, 0, 134, 101, 1)


class Rejected(RuntimeError):
    pass


def setup(machine):
    draft = Draft(machine, Ticket(0, 701), threading.Event())
    for action in ([11, 1001, 1, *ascii_words("input", 16)], [26, 308], [27, 308, -4321]):
        draft.stage(action)
    return draft.commit()


def verify_and_install(draft, before, reference):
    """Execute only the proposed graph on throwaway draft rows, then replay its bytes."""
    candidate = draft.current()
    actions = draft.actions.copy()
    try:
        if any(candidate[key] != before[key] for key in ("rows", "columns", "cells", "objectives", "title")):
            raise Rejected("Changed unrelated state")
        if len(candidate["functions"]) != 1 or candidate["functions"][0]["event"] != 1:
            raise Rejected("Expected an arrival binding")
        for x in PROBES:
            state = draft.stage([24, x])
            if state["functions"][0]["result"] != reference(x):
                raise Rejected("Candidate mismatch")
    finally:
        draft.abort()
    if draft.machine.state() != before:
        raise Rejected("Probe escaped its transaction")
    replay = Draft(draft.machine, draft.ticket, threading.Event())
    try:
        for action in actions:
            replay.stage(action)
        if candidate != replay.current():
            raise Rejected("Candidate changed after verification")
        return replay.commit()
    finally:
        replay.abort()


def disconnected(machine, inputs, reference, last):
    start = time.perf_counter()
    restored = machine.restart()
    restart_ms = 1000*(time.perf_counter()-start)
    durations, outputs = [], []
    for x in inputs:
        start = time.perf_counter()
        restored = machine.request([6, restored["revision"], 0, x])
        durations.append(1000*(time.perf_counter()-start))
        outputs.append(restored["functions"][0]["result"])
    expected = [reference(x) for x in inputs]
    return dict(inputs=inputs, outputs=outputs, expected=expected,
                literal_replay=[last]*len(inputs), replay_correct=sum(y == last for y in expected),
                matches=sum(a == b for a,b in zip(outputs, expected, strict=True)),
                wall_ms=durations, restart_ms=restart_ms, calls=0,
                per_second=1000*len(inputs)/sum(durations),
                cold_equal=machine.restart() == restored, sentinel=restored["cells"] == [{"id":308,"value":-4321}])


def trial(machine, provider, task, requested, record):
    setup(machine)
    description, reference, change, next_ref = task
    history = []
    incremental_ms = []
    for i, x in enumerate([4, -7, 13]):
        view = machine.request([6, machine.state()["revision"], 0, x])
        text = f"I want {description}. The input now is {x}. Show me the value."
        if i == 2 and requested:
            text += " Also save this as a reusable calculation called Reading for every future arrival."
        trace = []
        record["turns"].append({"text": text, "trace":trace})
        start = time.perf_counter()
        cycle = Cycle(machine, Decision(provider, threading.Event(), trace=trace), text,
                      Ticket(view["revision"], 800+i), tuple(history))
        outcome = cycle.run()
        elapsed = (time.perf_counter()-start)*1000
        effects = [item["value"] for item in outcome.displays if "value" in item]
        record["turns"][-1].update(elapsed_ms=elapsed, displays=effects, disposition=outcome.disposition,
                                  actions=cycle.draft.actions.copy())
        if cycle.draft.open:
            record["early_candidate"] = i < 2
            start = time.perf_counter()
            installed = verify_and_install(cycle.draft, view, reference)
            construction = elapsed+1000*(time.perf_counter()-start)
            record.update(installation=installed["functions"][0], construction_ms=construction,
                          construction_calls=sum(t["kind"] == "decision" for t in trace))
            provider.cancel()
            output = disconnected(machine, HELD, reference, installed["functions"][0]["result"])
            record["disconnected"] = output
            if output["matches"] != len(HELD) or not output["sentinel"] or not output["cold_equal"]:
                raise Rejected("Held-out or persistence failure")
            if incremental_ms:
                benefit = sum(incremental_ms)/len(incremental_ms)-sum(output["wall_ms"])/len(HELD)
                record["break_even_estimate"] = math.ceil(construction/benefit) if benefit > 0 else None
            provider.connect()
            state = machine.state()
            change_trace = []
            record["change_trace"] = change_trace
            correction = Cycle(machine, Decision(provider, threading.Event(), trace=change_trace),
                               f"Replace the calculation: now I want {change} on every arrival.",
                               Ticket(state["revision"], 910), tuple(history))
            corrected = correction.run()
            if corrected.disposition != "preview":
                raise Rejected("No modification")
            modified = verify_and_install(correction.draft, state, next_ref)
            provider.cancel()
            record["modified"] = disconnected(machine, CHANGED, next_ref, modified["functions"][0]["result"])
            return
        if effects != [reference(x)] or not any(t.get("action", [None])[0] == 31 for t in trace):
            raise Rejected("Failed incremental execution")
        incremental_ms.append(elapsed)
        history.append(f"{text} Observed {effects[0]}.")
    record["materialized"] = False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    for requested in (False, True):
        for index, task in enumerate(TASKS):
            stem = f"{'requested' if requested else 'autonomous'}-{index}"
            record = {"requested":requested, "case":index, "turns":[]}
            provider = Scorer(args.port)
            try:
                with Machine(args.image, args.out/(stem+".raw")) as machine:
                    trial(machine, provider, task, requested, record)
            except (OSError, RuntimeError, ValueError, EOFError) as error:
                record["failure"] = str(error) if isinstance(error, Rejected) else type(error).__name__
            finally:
                provider.cancel()
                (args.out/(stem+".json")).write_text(json.dumps(record)+"\n")


if __name__ == "__main__":
    main()
