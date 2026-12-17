"""C: simulated release times and capacity, real bounded VM worker execution."""
import argparse
import json
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from .benchmark import quantile
from .decision import Choice, Decision
from .service import Scorer
from .wire import Machine

POLICIES = ("fifo", "priority", "edf", "adaptive")


@dataclass(frozen=True)
class Job:
    handle: int
    category: str
    release: int
    cost: int
    deadline: int
    start: int
    step: int


def workload(order: int, variation: int) -> list[Job]:
    # Release times and deadlines are synthetic slot indexes, not CPU milliseconds.
    jobs = []
    for i in range(4):
        at = 7*i
        jobs.extend([Job(201, "background", at, 4+variation, at+8, 40+i, -3),
                     Job(202, "interactive", at+(i+variation)%2, 1+i%2, at+3, -9+i, 5)])
    return jobs


def pick(arm, policy, candidates, preferred, now, waits, state):
    if arm == "fifo":
        return min(candidates, key=lambda x: (x.release, x.handle)).handle
    if arm == "priority":
        return min(candidates, key=lambda x: (x.category != "interactive", x.release)).handle
    if arm == "edf":
        return min(candidates, key=lambda x: (x.deadline, x.release)).handle
    if arm == "adaptive":
        return min(candidates, key=lambda x: (
            waits[x.handle] < 4, x.deadline-now > state[x.handle].remaining,
            x.category != preferred, x.deadline, x.release)).handle
    obs = {"time": now, "preference": preferred, "available_quanta": 1,
           "jobs": [dict(asdict(j), remaining=state[j.handle].remaining, wait=waits[j.handle])
                    for j in candidates]}
    return policy.score(json.dumps(obs),
                        "Respect the current preference while avoiding deadlines and starvation. "
                        "Which job should receive this quantum?",
                        [Choice(j.handle, f"{j.category} worker {j.handle}") for j in candidates]
                        + [Choice(0, "Defer all jobs and sleep until the next slot")])


def run(machine, arm, order, variation, primary=None, reason=None):
    jobs = workload(order, variation)
    remaining = jobs.copy()
    waiting = {201: 0, 202: 0}
    rev = machine.state()["revision"]
    active = {}
    trace, completed, choices = [], [], []
    start = time.perf_counter()
    max_wait = idle = 0
    for t in range(36):
        capacity = 0 if t in (3, 11+variation, 20) else 1
        preferred = ("interactive", "background")[(order+t//6)%2]
        for job in remaining.copy():
            if t >= job.release and job.handle not in active:
                machine.immediate([32, rev, 0, job.handle, 7, job.start, job.step, job.cost])
                active[job.handle] = job
                remaining.remove(job)
                waiting[job.handle] = t-job.release
        if not active and not remaining:
            break
        if not active or not capacity:
            for h in active:
                waiting[h] += 1
            choices.append({"slot": t, "capacity": capacity, "granted": None})
            continue
        state = {j.handle: j for j in machine.workers(rev)}
        decision = Decision(primary, threading.Event(), remaining=8, fallback=reason, trace=trace)
        handle = pick(arm, decision, list(active.values()), preferred, t, waiting, state)
        choices.append({"slot": t, "capacity": capacity, "preference": preferred, "granted": handle,
                        "eligible": list(active)})
        if not handle:
            idle += 1
        for h in active:
            waiting[h] = 0 if h == handle else waiting[h]+1
        max_wait = max(max_wait, *waiting.values())
        if not handle:
            continue
        machine.immediate([33, rev, 0, handle])
        after = {j.handle: j for j in machine.workers(rev)}
        if any(before != after[h] for h,before in state.items() if h != handle):
            raise RuntimeError("A grant changed the other worker")
        worker = after[handle]
        job = active[handle]
        if worker.error or worker.value != job.start+job.step*worker.completed:
            raise RuntimeError("Incorrect VM progress")
        if worker.phase == "done":
            completed.append(dict(asdict(active.pop(handle)), finish=t+1, value=worker.value))
    duration = time.perf_counter()-start
    interactive = [j["finish"]-j["release"] for j in completed if j["category"] == "interactive"]
    return dict(arm=arm, order=order, variation=variation, execution="guest", timebase="synthetic slots",
                slots=len(choices), completed=completed, grants=choices, trace=trace, elapsed_s=duration,
                throughput=len(completed)/len(choices), max_wait=max_wait, voluntary_idle=idle,
                calls=len(trace), inference_ms=sum(d["elapsed_ms"] for d in trace),
                unfinished=len(jobs)-len(completed), missed=len(jobs)-sum(j["finish"]<=j["deadline"] for j in completed),
                interactive_p50=quantile(interactive,.5) if interactive else None,
                interactive_p95=quantile(interactive,.95) if interactive else None)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--arm", choices=(*POLICIES,"qwen","gs1","hybrid"), required=True)
    parser.add_argument("--port", type=int)
    parser.add_argument("--reason-port", type=int)
    args = parser.parse_args()
    if args.arm not in POLICIES and not args.port or args.arm == "hybrid" and not args.reason_port:
        parser.error("Provide the approved service ports.")
    args.out.mkdir(parents=True, exist_ok=False)
    primary = Scorer(args.port) if args.port else None
    reason = Scorer(args.reason_port) if args.arm == "hybrid" else None
    with Machine(args.image, args.out/"disk.raw") as guest:
        for order in (0,1):
            for variation in (0,1):
                guest.restart()
                result = run(guest, args.arm, order, variation, primary, reason)
                with (args.out/f"{order}-{variation}.json").open("x") as stream:
                    json.dump(result, stream)
                print({k:v for k,v in result.items() if k not in ("trace","completed","grants")})


if __name__ == "__main__":
    main()
