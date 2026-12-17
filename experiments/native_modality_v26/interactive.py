"""Additional user-granted worker controls outside the frozen panel."""
from dataclasses import dataclass

from .controller import Cycle, OPERATORS, Outcome, numbers, spans
from ..native_modality_v25.wire import Refused
from .transaction import Superseded, Uncertain
from .wire import ProtocolError, Worker


@dataclass(frozen=True)
class Proposal:
    op: int
    handle: int
    args: tuple[int, ...]
    label: str


class Interactive(Cycle):
    proposed: Proposal | None = None

    def scope_history(self):
        if not self.history:
            return
        choices = [(0, "Independent request; use no prior message")]
        choices.extend((i, f"Follow up on message {i}") for i in range(1,len(self.history)+1))
        index = self.ask("Which earlier human message, if any, is needed to interpret the current request? "
                         "Prior messages are numbered oldest first. Do not combine unrelated goals.", choices)
        self.history = (self.history[index-1],) if index else ()
        if self.history:
            available = self.text+"\n"+self.history[0]
            self.words = spans(available)
            self.numbers = numbers(available)

    def menu(self):
        menu = super().menu()
        if not self.draft.open:
            menu.append((32, "Manage a temporary worker or start a bounded job"))
        return menu

    def propose(self):
        allowed = {32: ("Prepare a job", ("empty","done","failed","cancelled")),
                   33: ("Run one step", ("ready","running")),
                   34: ("Pause", ("running",)), 35: ("Resume", ("suspended",)),
                   36: ("Cancel", ("running","suspended","ready"))}
        menu = [(k,name) for k,(name,phases) in allowed.items() if any(j.phase in phases for j in self.jobs)]
        op = self.ask("Which worker operation?", menu)
        name, phases = allowed[op]
        target = self.ask("Which worker?", [(j.handle, f"{j.handle}: {j.phase} · {j.value}")
                                             for j in self.jobs if j.phase in phases])
        label = f"{name} · worker {'A' if target == 201 else 'B'}"
        args = ()
        if op == 32:
            action = self.ask("Which binary operation should each step apply?",
                              [(n, OPERATORS[n][0]) for n in range(7,17)])
            base = self.scalar("Starting value?")
            operand = self.scalar("Right operand for each step?")
            steps = self.ask("How many steps?", [(v,str(v)) for v in self.numbers if 1 <= v <= 4096])
            args = (action,base,operand,steps)
            label += f"\n{OPERATORS[action][0].capitalize()} starting at {base}, with {operand} for {steps} steps."
        self.proposed = Proposal(op, target, args, label)

    def perform(self, op):
        if op == 32:
            self.propose()
            return Outcome("worker")
        return super().perform(op)

    def confirm_worker(self, capacity):
        with self.machine.lock:
            self.draft.current()
            candidate = self.proposed
            rev = self.state["revision"]
            if not candidate or self.machine.workers(rev) != self.jobs:
                raise Superseded
            if candidate.op in (33,35) and not capacity:
                raise Superseded
            row = [candidate.op, rev, 0, candidate.handle, *candidate.args]
            try:
                reply = self.machine.immediate(row)
                worker = Worker.parse(candidate.handle, reply)
            except Refused:
                raise
            except (OSError, ProtocolError, ValueError) as error:
                raise Uncertain from error
            self.policy.trace.append({"kind":"guest", "action":row, "worker":worker.handle,
                                      "status":worker.phase, "value":worker.value, "elapsed_ms":self.machine.elapsed[-1]})
            return worker


class ReviewEach(Interactive):
    """A human requests review after one mutation, not automatic completion."""

    def perform(self, op):
        result = super().perform(op)
        if result is None and self.draft.open:
            self.policy.trace.append({"kind":"validation", "effect":"One-change review limit"})
            return Outcome("preview", self.displays)
        return result
