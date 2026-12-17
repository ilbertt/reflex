"""Exploratory, explicitly scoped numerical authoring. Not an autonomous D score."""
import json
import sys
import threading
import time
from pathlib import Path

from .controller import Cycle, OPERATORS
from .decision import Decision
from .materialize import CHANGED, HELD, TASKS, Rejected, disconnected, setup, verify_and_install
from .service import Scorer
from .transaction import Ticket
from .wire import Machine


class Editor(Cycle):
    """Same expression grammar and typed lowering; do not reveal prior test inputs."""

    def scalar(self, prompt):
        # An accumulator seed cannot point into the previous held-out rows.
        return self.literal(prompt)

    def evidence(self):
        return json.dumps({
            "request": self.text,
            "fields": self.state["columns"],
            "definitions": [{"id": f["id"], "name": f["name"], "nodes": f["tape"]}
                            for f in self.state["functions"]],
            "constant_pool": self.numbers,
        }, separators=(",", ":"))

    def author(self, replace):
        # Explicit editor permission, no choice of algorithm, mode or binding by host.
        op = 19 if replace else 12
        selected = self.ask("How should I respond to this request?",
                            [(op, "Replace the calculation" if replace else "Define a new calculation"),
                             (93, "Request more information"), (96, "Decline")])
        if selected != op:
            raise Rejected("No candidate proposed")
        self.construct(replace)
        target = self.state["functions"][0]["id"]
        event = self.ask("When should this calculation execute?",
                         [(0,"on manual request"),(1,"on each new record"),(2,"on a periodic timer")])
        period = self.literal("Timer interval in seconds?") if event == 2 else 1
        self.stage(15, target, event, period)


class LinkedEditor(Editor):
    """Same one-field probe grammar; separate operator and source choices."""

    def expression(self, target, role, depth=0):
        if depth >= 6:
            return self.source(target, role, depth, nested=False)
        operation = self.ask(f"Which operation produces the {role}?",
                             [(0,"Use a value directly without an operation"),
                              *((op, description) for op,(description,_) in OPERATORS.items())])
        if operation == 0:
            return self.source(target, role, depth, nested=False)
        name, arity = OPERATORS[operation]
        roles = {1:("input",), 2:("left","right"), 3:("condition","true","false")}
        for side in roles[arity]:
            self.source(target, f"{side} operand of {name}", depth+1, nested=depth+1 < 6)
        self.stage(13,target,operation,0)

    def source(self, target, role, depth, *, nested):
        menu = [(c["id"], f"Current record field: {c['name']}") for c in self.state["columns"]]
        menu.extend([(3,"Previous accumulator"),(4,"Record count"),(5,"Record index"),(6,"Month")])
        menu.extend((100+i,f"Constant {value}") for i,value in enumerate(self.numbers))
        if nested:
            menu.append((0,"Compute another expression for this operand"))
        selected = self.ask(f"Which source supplies the {role}?",menu)
        if selected == 0:
            self.expression(target, role, depth)
        elif selected >= 1001:
            self.stage(13,target,1,selected)
        elif selected >= 100:
            self.stage(13,target,2,self.numbers[selected-100])
        else:
            self.stage(13,target,selected,0)


def attempt(machine, provider, description, reference, change, row, editor_type=Editor):
    before = machine.state()
    text = ("Replace" if change else "Define")+" a calculation named Reading. "
    text += f"For each new record I want {description}."
    trace = []
    row.update(text=text, trace=trace, installed=False, passed=False)
    policy = Decision(provider, threading.Event(), trace=trace)
    editor = editor_type(machine, policy, text, Ticket(before["revision"], 970+int(change)))
    start = time.monotonic()
    try:
        editor.author(change)
        policy.check()
        row["candidate"] = editor.state["functions"][0]
        if row["candidate"]["name"] != "Reading":
            raise Rejected("Wrong calculation identity")
        provider.cancel()
        installed = verify_and_install(editor.draft, before, reference)
        row["installed"] = True
        row["construction_ms"] = 1000*(time.monotonic()-start)
        output = disconnected(machine, CHANGED if change else HELD, reference,
                              installed["functions"][0]["result"])
        row["disconnected"] = output
        row["passed"] = (output["matches"] == len(output["inputs"])
                         and output["sentinel"] and output["cold_equal"])
    finally:
        row["calls"] = len([t for t in trace if t["kind"] == "decision"])
        row["elapsed_ms"] = 1000*(time.monotonic()-start)
        editor.draft.abort()
        if not row["installed"] and before != machine.state():
            raise AssertionError("Rejected graph changed saved state")


def run(image, out, port, editor_type=Editor):
    out.mkdir(parents=True, exist_ok=False)
    for i, (goal, oracle, change, changed) in enumerate(TASKS):
        record = {"case":i, "scope":"explicit editor only", "grammar":editor_type.__name__, "initial":{}}
        provider = Scorer(port)
        part = record["initial"]
        try:
            with Machine(image, out/f"{i}.raw") as machine:
                setup(machine)
                machine.request([6,1,0,13])
                # This intervention uses digit literals, unlike the original D wording.
                attempt(machine,provider,goal.replace("seven","7"),oracle,False,part,editor_type)
                if part["passed"]:
                    part = record["change"] = {}
                    attempt(machine,provider,change.replace("eleven","11"),changed,True,part,editor_type)
        except (OSError, RuntimeError, ValueError, EOFError) as error:
            part["failure"] = str(error) if isinstance(error, Rejected) else type(error).__name__
        finally:
            provider.cancel()
            (out/f"{i}.json").write_text(json.dumps(record,allow_nan=False)+"\n")
        print("explicit editor", i, record["initial"].get("passed"), part.get("failure"),flush=True)


if __name__ == "__main__":
    if sys.argv[4:] not in ([],["--linked"]):
        raise SystemExit("Expected image, new output directory, port and optional --linked")
    run(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), LinkedEditor if sys.argv[4:] else Editor)
