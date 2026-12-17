"""Replay literal immediate packets from the unsuccessful D trials on a fresh guest."""
import json
import sys
import time
from pathlib import Path

from .materialize import HELD, TASKS, setup
from .paired import records
from .wire import Machine


def replay(archive, image, dest):
    cases = records(archive, "D/")
    if set(cases) != {f"{arm}-{i}" for arm in ("autonomous","requested") for i in range(len(TASKS))}:
        raise ValueError("Missing or repeated trial")
    dest.mkdir(exist_ok=False, parents=True)
    results = {}
    for key, case in sorted(cases.items()):
        if key != ("requested" if case["requested"] else "autonomous")+"-"+str(case["case"]):
            raise ValueError("Mismatched trial")
        trace = case["turns"][0]["trace"]
        packets = [t for t in trace if t["kind"] == "guest"]
        if any(t["action"][0] != 31 for t in packets):
            raise ValueError("Not a pure arithmetic trace")
        reference = TASKS[case["case"]][1]
        outputs, durations = [], []
        with Machine(image, dest/(key+".raw")) as guest:
            state = setup(guest)
            for value in HELD:
                state = guest.request([6,state["revision"],0,value])
                start = time.perf_counter()
                output = None
                for packet in packets:
                    op, *args = packet["action"]
                    output, fuel = guest.immediate([op,state["revision"],0,*args])
                    if output != packet["value"] or not 0 < fuel <= 128:
                        raise ValueError("Replayed action differs")
                durations.append(1000*(time.perf_counter()-start))
                outputs.append(output)
            if guest.restart() != state:
                raise ValueError("Replay changed durable state")
        expected = [reference(x) for x in HELD]
        results[key] = dict(actions=[p["action"] for p in packets], inputs=HELD,
                            outputs=outputs, expected=expected, calls=0,
                            matches=sum(a == b for a,b in zip(outputs, expected, strict=True)),
                            compute_ms=durations if packets else None)
    (dest/"replay.json").write_text(json.dumps(results,sort_keys=True)+"\n")
    for key, trial in results.items():
        print(key, len(trial["actions"]), trial["matches"], len(trial["inputs"]))


if __name__ == "__main__":
    replay(*map(Path,sys.argv[1:]))
