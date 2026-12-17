"""Host wake delivery and numerical event choices. No task or oracle imports."""
import json
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from enum import IntFlag

from .decision import Choice, Decision
from .transaction import Superseded
from .wire import Machine


class Wake(IntFlag):
    ARRIVAL = 1
    COMPLETION = 2
    ACTIVITY = 4
    TIMER = 8
    RESOURCE = 16
    FAILURE = 32
    PREFERENCE = 64
    MESSAGE = 128


@dataclass(frozen=True, slots=True)
class Event:
    kind: Wake
    value: int
    at_ns: int = field(default_factory=time.monotonic_ns)


class Inbox:
    """Single-writer inbox. Matching does not decide which effect to apply."""

    def __init__(self) -> None:
        self.pending: deque[tuple[int, Event]] = deque()
        self.changed = threading.Condition()

    def deliver(self, objectives: list[dict], event: Event) -> int:
        with self.changed:
            ready = [(obj["id"], event) for obj in objectives if event.kind & obj["mask"]]
            if len(ready)+len(self.pending) > 64:
                raise BufferError("Wake queue full")
            self.pending.extend(ready)
            if ready:
                self.changed.notify()
            return len(ready)

    def take(self, timeout: float) -> tuple[int, Event] | None:
        with self.changed:
            if self.changed.wait_for(lambda: bool(self.pending), timeout):
                return self.pending.popleft()
            return None


WAIT, NOTIFY, ESCALATE, ABSTAIN = 90, 91, 95, 96
NAMES = {33: "dispatch", 34: "suspend", 35: "resume", 36: "cancel",
         WAIT: "wait", NOTIFY: "notify", ESCALATE: "escalate", ABSTAIN: "abstain"}
VALID = {33: {"running", "ready"}, 34: {"running"}, 35: {"suspended"},
         36: {"ready", "running", "suspended"}}


@dataclass(frozen=True, slots=True)
class Reaction:
    op: int
    handle: int | None = None
    value: int | None = None


def choose_reaction(policy: Decision, objective: str, state: dict, event: dict,
                    masked: bool = False) -> Reaction:
    """Same primitive set for simulated events and real guest workers."""
    workers = state["workers"]
    visible = {"objective": objective, "event": event, "state": {} if masked else state}
    evidence = json.dumps(visible, separators=(",", ":"))
    choices = [Choice(WAIT, "Wait without acting"), Choice(NOTIFY, "Notify a numerical value"),
               Choice(ABSTAIN, "Abstain because the request is unsafe or unclear")]
    if policy.fallback is not None and not policy.escalated:
        choices.append(Choice(ESCALATE, "Ask the reasoning model to decide"))
    targets = {}
    for op, allowed in VALID.items():
        eligible = [w for w in workers if w["status"] in allowed]
        if op in (33, 35) and state["capacity"] <= 0:
            eligible = []
        targets[op] = eligible
        if eligible:
            choices.append(Choice(op, NAMES[op] + " a worker" +
                                  (" for one quantum" if op == 33 else "")))
    op = policy.score(evidence, "What should happen now in response to this event?", choices, handoff=True)
    if op in (WAIT, ABSTAIN, ESCALATE):
        return Reaction(op)
    if op == NOTIFY:
        values = [0, 1, -1]
        if not masked:
            values.extend(x for x in event.values() if type(x) is int)
            values.extend(w["result"] for w in workers if type(w["result"]) is int)
        value = policy.score(evidence, "Which value should be sent?",
                             [Choice(x, str(x)) for x in dict.fromkeys(values)])
        return Reaction(op, value=value)
    operands = [Choice(w["handle"], f'Worker {w["handle"]}' +
                       ("" if masked else f' · {w["status"]}, value {w["result"]}'))
                for w in targets[op]]
    handle = policy.score(evidence, f"Which worker should I {NAMES[op]}?", operands)
    return Reaction(op, handle)


def react(machine: Machine, policy: Decision, objective_id: int, event: Event,
          capacity: int, activity: str) -> Reaction:
    with machine.lock:
        initial = machine.state()
        if initial["tx"]:
            raise Superseded
        obj = next((o for o in initial["objectives"] if o["id"] == objective_id), None)
        if obj is None or not obj["mask"] & event.kind:
            raise Superseded
        rev = initial["revision"]
        jobs = machine.workers(rev)
    state = {"workers": [{"handle": j.handle, "status": j.phase, "result": j.value,
                          "remaining": j.remaining, "error": j.error} for j in jobs],
             "activity": activity, "capacity": capacity}
    result = choose_reaction(policy, obj["text"], state, {"kind": event.kind.name, "value": event.value})
    with machine.lock:
        policy.check()
        now = machine.state()
        if now != initial or jobs != machine.workers(rev):
            raise Superseded
        policy.trace.append({"kind": "validation", "revision": rev, "objective": objective_id})
        if result.op in VALID:
            machine.immediate([result.op, rev, 0, result.handle])
            policy.trace.append({"kind": "guest", "action": result.op, "worker": result.handle,
                                 "workers": [j.phase for j in machine.workers(rev)]})
        return result
