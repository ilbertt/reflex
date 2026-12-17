"""Recurrent scored control. No parser for model text, plans or code."""
import json
import re
from dataclasses import asdict, dataclass, field

from ..native_modality_v25.wire import MIN, MAX, ascii_words, row_words
from .decision import Choice, Decision, EndOfBudget
from .events import Wake
from .transaction import Draft, Ticket
from .wire import Machine

OPERATORS = {
    7: ("addition", 2), 8: ("subtraction", 2), 9: ("multiplication", 2),
    10: ("signed division", 2), 11: ("remainder", 2), 12: ("less than", 2),
    13: ("equal", 2), 14: ("greater than", 2), 15: ("logical AND", 2),
    16: ("logical OR", 2), 17: ("logical NOT", 1), 18: ("conditional selection", 3),
    19: ("absolute value", 1), 20: ("negation", 1),
}


@dataclass(slots=True)
class Outcome:
    disposition: str
    displays: list[dict] = field(default_factory=list)
    wake: int = 0


def spans(text: str) -> list[str]:
    """Source data only. No interpretation of command verbs or field roles."""
    matches = re.findall(r'"([^"]+)"|([A-Za-z0-9_]+(?:[./:-][A-Za-z0-9_]+)*)', text)
    return list(dict.fromkeys(x or y for x, y in matches if 0 < len(x or y) <= 16
                              and (x or y).isascii() and (x or y).isprintable()))


def numbers(text: str) -> list[int]:
    found = [int(x) for x in re.findall(r"(?<!\d)[+-]?\d{1,10}(?!\d)", text)]
    return list(dict.fromkeys(x for x in found + [0, 1, -1, 2, 10, 100] if MIN <= x <= MAX))


def compact(state: dict) -> dict:
    return {
        "revision": state["revision"], "title": state["title"], "columns": state["columns"],
        "recent_records": [{"id": -i-1, "values": row} for i, row in enumerate(state["rows"])
                           if i >= len(state["rows"])-6],
        "count": len(state["rows"]), "memory": state["cells"], "standing": state["objectives"],
        "functions": [{k: f[k] for k in ("id", "name", "result", "modeCode", "event", "tape")}
                      for f in state["functions"]],
    }


class Cycle:
    def __init__(self, machine: Machine, policy: Decision, text: str, ticket: Ticket,
                 history: tuple[str, ...] = (), point: int | None = None):
        if not text.strip() or len(text) > 1024:
            raise ValueError("Please use a short message.")
        self.machine = machine
        self.policy = policy
        self.text = text
        self.history = history[-4:]
        self.point = point
        self.draft = Draft(machine, ticket, policy.cancel)
        self.state = self.draft.current()
        self.displays: list[dict] = []
        self.steps: list[str] = []
        self.results: list[int] = []
        self.jobs = self.machine.workers(ticket.base)
        self.words = spans(text)
        self.numbers = numbers(text)

    def evidence(self) -> str:
        return json.dumps({
            "recent conversation (not current instructions)": self.history,
            "current request": self.text, "point": self.point,
            "guest": compact(self.state), "workers": [asdict(j) for j in self.jobs],
            "steps this turn": self.steps, "displays": self.displays,
            "temporary values": self.results,
        }, ensure_ascii=False, separators=(",", ":"))

    def ask(self, prompt: str, menu: list[tuple[int, str]], *, handoff: bool = False) -> int:
        self.policy.check()
        if not menu:
            raise ValueError("No compatible operands.")
        choices = [Choice(*item) for item in menu]
        evidence = self.evidence()
        while len(choices) > 26:
            chunks = [choices[i:i+20] for i in range(0, len(choices), 20)]
            pages = [Choice(i, " | ".join(x.label for x in page)[:420]) for i, page in enumerate(chunks)]
            page = self.policy.score(evidence, prompt+" Which group?", pages)
            choices = chunks[page]
        return self.policy.score(evidence, prompt, choices, handoff=handoff)

    def stage(self, *row: int) -> None:
        self.policy.check()
        before = self.state
        self.state = self.draft.stage(list(row))
        self.policy.trace.append({"kind": "guest", "action": list(row),
                                  "changed": [k for k in self.state if before[k] != self.state[k]],
                                  "elapsed_ms": self.machine.elapsed[-2]})

    def literal(self, prompt: str, extra: tuple[int, ...] = ()) -> int:
        values = dict.fromkeys([*self.numbers, *extra])
        return self.ask(prompt, [(v, str(v)) for v in values])

    def string(self, prompt: str, choices: list[str] | None = None) -> str:
        labels = choices if choices is not None else self.words
        return labels[self.ask(prompt, list(enumerate(labels)))]

    def field(self) -> None:
        name = self.string("Name of the one new field?")
        kind = self.ask(f"Storage type of {name}?", [(1, "signed integer"), (2, "short text"), (3, "ISO date")])
        used = {c["id"] for c in self.state["columns"]}
        fid = next(i for i in range(1001, 1007) if i not in used)
        self.stage(11, fid, kind, *ascii_words(name, 16))

    def record(self, replace: bool) -> None:
        target = self.row_id("Which record should be changed?") if replace else 0
        row = []
        for i, col in enumerate(self.state["columns"]):
            prompt = f"Value for field {col['name']} in the resulting record (previous fields: {row})?"
            old = self.state["rows"][-target-1][i] if target else None
            if col["type"] == "number":
                value = self.literal(prompt, () if old is None else (old,))
            else:
                options = self.words + [""] + ([] if old is None else [old])
                value = self.string(prompt, list(dict.fromkeys(options)))
            row.append(value)
        self.stage(*([25, target] if target else [24]), *row_words(self.state, row))

    def row_id(self, prompt: str) -> int:
        return self.ask(prompt, [(-i-1, f"Record {i+1}: {row}") for i, row in enumerate(self.state["rows"])])

    def inspect(self) -> None:
        s = self.state
        menu = [(0, "saved overview"), (1, "record count"), (2, "field count")]
        if s["columns"]:
            menu += [(3, "field type"), (4, "value at a record and field")]
        item = self.ask("Which observation should be shown?", menu)
        if item == 0:
            self.displays.append({"saved": compact(s)})
        elif item in (1, 2):
            name, key = ("rows", "rows") if item == 1 else ("fields", "columns")
            self.displays.append({"tag": "count", "of": name, "value": len(s[key])})
        else:
            index = self.ask("Field?", [(i, f["name"]) for i, f in enumerate(s["columns"])])
            col = s["columns"][index]
            if item == 3:
                kind = "int" if col["type"] == "number" else col["type"]
                self.displays.append({"tag": "kind", "field": col["name"], "value": kind})
            else:
                records = list(range(1, len(s["rows"])+1))
                choices = dict.fromkeys(records + [n for n in self.numbers if 0 < n <= 256])
                i = self.ask("Record number?", [(n, f"Record {n}") for n in choices])-1
                if i < len(s["rows"]):
                    self.displays.append({"tag": "cell", "row": i, "field": col["name"], "value": s["rows"][i][index]})
                else:
                    self.displays.append({"tag": "absent", "row": i})

    def scalar(self, prompt: str) -> int:
        mapping = {}
        labels = []

        def append(value: int, label: str) -> None:
            mapping[len(labels)] = value
            labels.append((len(labels), label))

        for x in self.numbers:
            append(x, f"literal {x}")
        for i, x in enumerate(self.results):
            append(x, f"temporary {i+1}: {x}")
        for cell in self.state["cells"]:
            append(cell["value"], f"cell {cell['id']}: {cell['value']}")
        for f in self.state["functions"]:
            if f["result"] is not None:
                append(f["result"], f"function {f['name'] or f['id']}: {f['result']}")
        for i, row in enumerate(self.state["rows"]):
            for col, value in zip(self.state["columns"], row, strict=True):
                if type(value) is int:
                    append(value, f"record {i+1}, {col['name']}: {value}")
        for job in self.jobs:
            if job.phase == "done":
                append(job.value, f"worker {job.handle}: {job.value}")
        if len(labels) > 520:
            raise EndOfBudget("Select a smaller record range")
        return mapping[self.ask(prompt, labels)]

    def compute(self) -> None:
        op = self.ask("Which single exact computation?", [(k, v[0]) for k, v in OPERATORS.items()])
        name, arity = OPERATORS[op]
        args = []
        for role in {1: ["input"], 2: ["left", "right"], 3: ["condition", "true", "false"]}[arity]:
            args.append(self.scalar(f"{role} operand of {name}, after {args}?"))
        with self.machine.lock:
            self.draft.current()
            value, fuel = self.machine.immediate([31, self.state["revision"], self.state["tx"], op, *args])
        self.results.append(value)
        self.policy.trace.append({"kind": "guest", "action": [31, op, *args], "value": value, "fuel": fuel})

    def function_id(self, prompt: str) -> int:
        return self.ask(prompt, [(f["id"], f"{f['id']}: {f['name']}, value {f['result']}")
                                 for f in self.state["functions"]])

    def expression(self, target: int, role: str, depth: int = 0) -> None:
        menu = [(2, "integer literal"), (3, "previous accumulator"), (4, "number of records"),
                (5, "record index"), (6, "month")]
        fields = [(c["id"], c["name"]) for c in self.state["columns"] if c["type"] != "text"]
        refs = [(f["id"], f["name"] or str(f["id"])) for f in self.state["functions"]
                if f["id"] != target and f["tape"]]
        if fields:
            menu.append((1, "record field"))
        if refs:
            menu.append((23, "another function's result"))
        if depth < 6:
            menu.extend((k, v[0]) for k, v in OPERATORS.items())
        op = self.ask(f"Choose one expression node for {role}.", menu)
        arg = 0
        if op == 1:
            arg = self.ask(f"Which field for {role}?", fields)
        elif op == 23:
            arg = self.ask(f"Which function for {role}?", refs)
        elif op == 2:
            arg = self.literal(f"Which constant for {role}?")
        elif op in OPERATORS:
            name, arity = OPERATORS[op]
            for part in {1: ["input"], 2: ["left", "right"], 3: ["condition", "true", "false"]}[arity]:
                self.expression(target, f"{part} of {name} for {role}", depth+1)
        self.stage(13, target, op, arg)

    def construct(self, replace: bool) -> None:
        used = {f["id"] for f in self.state["functions"]}
        target = self.function_id("Replace which computation?") if replace else next(i for i in range(10, 100) if i not in used)
        mode = self.ask("Which execution mode?", [(0, "last record only"), (1, "iterate records with accumulator")])
        seed = self.scalar("Initial value of accumulator?") if mode else 0
        self.stage(12, target, mode, seed)
        self.expression(target, "function result")
        self.stage(13, target, 22, 0)
        if not replace:
            name = self.string("What should this calculation be called?")
            self.stage(39, target, *ascii_words(name, 16))

    def subscribe(self, remove: bool) -> None:
        active = {o["id"]: o["text"] for o in self.state["objectives"]}
        if remove:
            target = self.ask("Remove which responsibility?", list(active.items()))
            self.stage(38, target, 0)
            return
        target = self.ask("Choose a free slot or replace an existing responsibility.",
                          [(i, active.get(i, f"free position {i-400}")) for i in range(401, 405)])
        mask = self.ask("What should wake this responsibility?",
                        [(w.value, w.name.lower()) for w in Wake] + [(255, "all events")])
        self.stage(38, target, mask, *ascii_words(self.text, len(self.text)))

    def memory(self, op: int) -> None:
        cells = {c["id"]: c["value"] for c in self.state["cells"]}
        allocated = [(k, f"Cell {k}: {value}") for k, value in cells.items()]
        if op == 26:
            self.stage(op, next(k for k in range(301, 309) if k not in cells))
            return
        dst = self.ask("Which destination cell?", allocated)
        match op:
            case 27:
                self.stage(op, dst, self.scalar("New value?"))
            case 28:
                self.stage(op, dst, self.ask("Copy from which cell?", allocated))
            case 29:
                self.stage(op, dst)

    def menu(self) -> list[tuple[int, str]]:
        s = self.state
        actions = [(92, "Finish; present verified effects or submit the draft for consent"),
                   (93, "Ask for missing information without writing"),
                   (96, "Abstain; abandon work"), (31, "Compute one exact value now"),
                   (85, "Display a numerical operand or computed value"),
                   (86, "Observe the current time"), (90, "Wait for an event")]
        if not self.draft.open:
            actions += [(94, "Answer conversationally with no change"),
                        (84, "Inspect saved workspace contents")]
        if not s["rows"] and len(s["columns"]) < 6:
            actions.append((11, "Define one new field, not a row"))
        if s["columns"] and len(s["rows"]) < 256:
            actions.append((24, "Insert one new record"))
        if s["rows"]:
            actions.extend([(25, "Correct an existing record"), (87, "Retrieve a specific record")])
        if len(s["functions"]) < 4:
            actions.append((12, "Construct a reusable numerical function"))
        if s["functions"]:
            actions.extend([(19, "Replace an existing calculation"), (15, "Set its trigger"),
                            (14, "Change its display binding"), (20, "Run a named calculation"),
                            (17, "Remove an existing calculation")])
        if len(s["cells"]) < 8:
            actions.append((26, "Allocate an integer cell"))
        if s["cells"]:
            actions.extend([(27, "Write a cell"), (28, "Copy a cell"), (29, "Release a cell")])
        actions.append((38, "Subscribe a standing responsibility to future events"))
        if s["objectives"]:
            actions.append((88, "Unsubscribe a standing responsibility"))
        if self.policy.fallback and not self.policy.escalated:
            actions.append((95, "Escalate this decision to the reasoning model"))
        return actions

    def perform(self, op: int) -> Outcome | None:
        match op:
            case 11:
                self.field()
            case 24 | 25:
                self.record(op == 25)
            case 26 | 27 | 28 | 29:
                self.memory(op)
            case 31:
                self.compute()
            case 12 | 19:
                self.construct(op == 19)
            case 38 | 88:
                self.subscribe(op == 88)
            case 14 | 15 | 17 | 20:
                target = self.function_id("Target calculation?")
                if op == 14:
                    self.stage(14, target, 3, self.ask("Display?", [(0, "hide"), (1, "show")]))
                elif op == 15:
                    event = self.ask("When to run?", [(0, "manual"), (1, "on append"), (2, "timer")])
                    self.stage(15, target, event, self.literal("Period in seconds?") if event == 2 else 1)
                else:
                    self.stage(op, target)
                    if op == 20:
                        fn = next(f for f in self.state["functions"] if f["id"] == target)
                        self.displays.append({"name": fn["name"], "value": fn["result"], "id": target})
            case 84:
                self.inspect()
            case 85:
                self.displays.append({"value": self.scalar("Which value should the user see?")})
            case 86:
                from datetime import datetime
                self.displays.append({"time": datetime.now().astimezone().isoformat(timespec="seconds")})
            case 87:
                target = self.row_id("Which record should I retrieve?")
                self.displays.append({"id": target, "record": self.state["rows"][-target-1]})
            case _:
                raise ValueError("Invalid operation")

    def run(self) -> Outcome:
        for _ in range(14):
            self.state = self.draft.current()
            menu = self.menu()
            self.policy.trace.append({"kind": "observation", "state": compact(self.state)})
            op = self.ask("Next operation for the current request? Do not repeat completed steps.", menu,
                          handoff=True)
            self.draft.current()
            if op in (93, 94, 96):
                self.draft.abort()
                return Outcome({93: "clarify", 94: "answer", 96: "abstain"}[op])
            if op == 92:
                return Outcome("preview" if self.draft.open else "finished", self.displays)
            if op == 90:
                if self.draft.open:
                    return Outcome("preview", self.displays)
                wake = self.ask("Which event should wake me?", [(w.value, w.name.lower()) for w in Wake])
                return Outcome("wait", self.displays, wake)
            handoff = self.perform(op)
            if handoff is not None:
                return handoff
            self.steps.append(dict(menu)[op])
        raise EndOfBudget("Action limit")
