"""Single writer. No network request is made while holding the admission lock."""
import threading
import time
from dataclasses import asdict

from ..native_modality_v25.wire import Refused, row_words
from .controller import compact
from .interactive import Interactive, ReviewEach
from .decision import Decision, EndOfBudget
from .events import Event, Inbox, NAMES, NOTIFY, Wake, react
from .transaction import Draft, Superseded, Ticket, Uncertain
from .wire import ProtocolError


def describe_change(before, after):
    details = []
    if before["columns"] != after["columns"]:
        details.append("Fields: " + ", ".join(c["name"] for c in after["columns"]))
    for i, row in enumerate(after["rows"]):
        adding = i >= len(before["rows"])
        if adding or row != before["rows"][i]:
            content = ", ".join(f"{c['name']}: {x}" for c, x in zip(after["columns"], row, strict=True))
            details.append(("New record — " if adding else f"Correction to record {i+1} — ")+content)
    if len(before["rows"]) > len(after["rows"]):
        details.append(f"Records remaining: {len(after['rows'])}")
    for family, noun in [("functions", "Calculation"), ("objectives", "Responsibility"), ("cells", "Memory")]:
        old = {obj["id"]: obj for obj in before[family]}
        new = {obj["id"]: obj for obj in after[family]}
        for key in old.keys()-new.keys():
            details.append(f"Remove {noun.lower()}: "+str(old[key].get("name") or old[key].get("text") or old[key].get("value", "")))
        for key, obj in new.items():
            if old.get(key) == obj:
                continue
            if family == "functions":
                value = obj["result"] if obj["result"] is not None else "no result yet"
                trigger = ["on request", "when data arrives", f"every {obj['period']} s"][obj["event"]]
                details.append(f"{obj['name'] or noun}: {value} · {trigger}")
            else:
                details.append(f"{noun}: " + str(obj.get("text", obj.get("value"))))
    return details


def render(display):
    if display.get("tag") == "absent":
        return f"Record {display['row']+1} isn’t present."
    if "field" in display:
        return f"{display['field']}: {display['value'] if display['value'] != '' else '(empty)'}"
    if display.get("tag") == "count":
        return f"{display['value']} {display['of']}"
    if "record" in display:
        values = ("(empty)" if value == "" else str(value) for value in display["record"])
        return "Record " + str(-display["id"]) + ": " + " · ".join(values)
    if "saved" in display:
        item = display["saved"]
        return (f"Records: {item['count']}. Saved values: {len(item['memory'])}. "
                f"Calculations: {len(item['functions'])}. Ongoing requests: {len(item['standing'])}.")
    if "time" in display:
        return display["time"]
    value = display["value"]
    return f"{display.get('name') or 'Result'}: {value if value is not None else 'no result yet'}"


class Session:
    def __init__(self, machine, primary=None, conversation=None, reasoning=None, *, review_each=False):
        self.machine = machine
        self.primary = primary
        self.talk = conversation
        self.reasoning = reasoning
        self.review_each = review_each
        self.guard = threading.RLock()
        self.view = machine.state()
        self.signal = threading.Event()
        self.thread = None
        self.cycle = None
        self.messages = []
        self.trace = []
        self.history = []
        self.pending = []
        self.point = None
        self.status = "idle"
        self.connected = False
        self.error = ""
        self.capacity = 1
        self.activity = "idle"
        self.inbox = Inbox()
        self.watch = None
        self.next_timer = time.monotonic()+15
        self.shutdown = threading.Event()
        self.deliveries = 0
        self.claim = None
        self.worker_ticket = None

    def note(self, text, role="reflex"):
        self.messages.append({"role": role, "text": text})
        del self.messages[:-100]

    def stop(self):
        with self.machine.lock:
            self.signal.set()
        for provider in (self.primary, self.reasoning, self.talk):
            if provider:
                provider.cancel()
        if self.cycle:
            self.cycle.draft.abort()
            self.cycle = None
        self.pending = []
        self.point = None
        self.watch = None
        with self.inbox.changed:
            self.inbox.pending.clear()
        self.status = "idle"

    def update(self):
        before = self.view
        self.view = self.machine.state()
        if before["revision"] != self.view["revision"] and not self.view["tx"]:
            self.trace.append({"kind": "materialized", "revision": self.view["revision"],
                               "effects": describe_change(before, self.view)})

    def state(self):
        with self.guard:
            if self.status == "idle":
                self.update()
            del self.trace[:-512]
            state = self.view
            workers = self.machine.workers(state["revision"], state["tx"]) if self.status == "idle" else ()
            return {"status": self.status, "connected": self.connected, "configured": bool(self.primary),
                    "ticket": asdict(self.cycle.draft.ticket) if self.status == "preview" else None,
                    "temporary": bool(self.cycle and self.cycle.proposed),
                    "messages": self.messages.copy(), "pending": self.pending.copy(), "error": self.error,
                    "canUndo": state["canUndo"], "workspace": compact(state),
                    "workers": [asdict(w) for w in workers], "point": self.point,
                    "events": len(self.inbox.pending), "deliveries": self.deliveries,
                    "activity": self.activity, "capacity": self.capacity,
                    "trace": self.trace[-96:], "calls": sum(e["kind"] == "decision" for e in self.trace)}

    def failure(self, error):
        if self.cycle:
            try:
                self.cycle.draft.abort()
            except (OSError, ValueError, ProtocolError):
                error = Uncertain()
            self.cycle = None
        self.status = "idle"
        self.pending = []
        self.trace.append({"kind": "rejected", "category": type(error).__name__})
        if isinstance(error, Uncertain):
            self.connected = False
            self.error = "I couldn’t verify the last machine action. Shut down and reopen this workspace before trying again. Temporary jobs won’t survive."
            self.status = "uncertain"
        elif isinstance(error, (ConnectionError, OSError, TimeoutError)):
            self.connected = False
            self.error = "The intelligence connection ended. Reconnect to continue. Saved calculations still run."
        elif isinstance(error, Superseded):
            self.error = "The workspace changed while I was thinking. Please check the latest values."
        elif isinstance(error, EndOfBudget):
            self.error = "I reached the limit for this turn. Try a smaller step."
        elif isinstance(error, Refused):
            self.error = "The machine refused that change. Check the values and try again."
        else:
            self.error = "I couldn’t finish that request. Please try a different description."

    def launch(self, callback, status):
        signal = self.signal = threading.Event()
        self.status = status
        self.error = ""

        def guarded():
            try:
                callback(signal)
            except (OSError, ValueError, RuntimeError, AssertionError, EOFError) as error:
                with self.guard:
                    if not signal.is_set():
                        self.failure(error)

        self.thread = threading.Thread(target=guarded, daemon=True)
        self.thread.start()

    def connect(self, signal):
        if not self.primary:
            raise ConnectionError
        self.primary.connect()
        if self.reasoning:
            self.reasoning.connect()
        with self.guard:
            if signal.is_set():
                return
            if self.signal is signal:
                self.connected = True
                self.status = "idle"
                self.deliveries = 0

    def infer(self, signal, text, ticket):
        with self.guard:
            if signal.is_set():
                return
            policy = Decision(self.primary, signal, fallback=self.reasoning, trace=self.trace)
            controller = ReviewEach if self.review_each else Interactive
            cycle = self.cycle = controller(self.machine, policy, text, ticket, tuple(self.history), self.point)
            self.point = None
        cycle.scope_history()
        outcome = cycle.run()
        message = None
        if outcome.disposition in ("answer", "clarify"):
            if self.talk:
                message = self.talk.answer(outcome.disposition, [*cycle.history, text], signal)
            elif outcome.disposition == "clarify":
                message = "Which value or record did you mean?"
            else:
                message = "I need the conversational model for a general question."
        with self.guard:
            if signal.is_set():
                return
            cycle.draft.current()
            if outcome.disposition in ("preview", "worker"):
                self.pending = ([cycle.proposed.label] if cycle.proposed else
                                describe_change(self.view, cycle.state))
                if not self.pending:
                    raise ValueError("No visible change")
                if self.review_each and not cycle.proposed:
                    self.pending.insert(0, "One change for review. The full request may need more steps.")
                self.status = "preview"
                return
            if outcome.disposition != "abstain":
                self.history = [*self.history[-3:], text]
            self.cycle = None
            self.status = "idle"
            for display in outcome.displays:
                self.note(render(display))
            if message:
                self.note(message, "discussion")
                self.trace.append({"kind":"discussion", "mode":outcome.disposition})
            elif outcome.wake:
                self.watch = {"id": 0, "mask": outcome.wake, "text": text}
                self.note("Waiting for " + Wake(outcome.wake).name.lower() + ".")
            elif not outcome.displays:
                self.note("I didn’t make any changes.")

    def admit(self, ticket):
        if ticket.matches(self.view) or ticket == self.worker_ticket:
            return
        if not self.cycle or self.status != "preview" or ticket != self.cycle.draft.ticket:
            raise Superseded
        before = self.view
        if self.cycle.proposed:
            worker = self.cycle.confirm_worker(self.capacity)
            self.history = [*self.history[-3:], self.cycle.text]
            self.worker_ticket = ticket
            self.cycle = None
            self.pending = []
            self.status = "idle"
            self.note(f"Worker {'A' if worker.handle == 201 else 'B'}: {worker.phase}. Value: {worker.value}.")
            if worker.phase in ("done","failed"):
                self.emit(Wake.COMPLETION if not worker.error else Wake.FAILURE, worker.value)
            return
        saved = self.cycle.draft.commit()
        self.history = [*self.history[-3:], self.cycle.text]
        self.view = saved
        self.cycle = None
        self.pending = []
        self.status = "idle"
        self.note("Saved.\n" + "\n".join(describe_change(before, saved)))
        self.trace.append({"kind": "validation", "revision": saved["revision"], "receipt": saved["receipt"]})
        if len(saved["rows"]) > len(before["rows"]):
            self.emit(Wake.ARRIVAL, len(saved["rows"]))

    def emit(self, kind, value):
        event = Event(kind, value)
        listeners = self.view["objectives"].copy()
        if self.watch and self.watch["mask"] & kind:
            listeners.append(self.watch)
        try:
            count = self.inbox.deliver(listeners, event)
        except BufferError:
            self.error = "Too many pending events. The latest one was not queued."
            return
        if count:
            self.trace.append({"kind": "wake", "event": kind.name, "value": value})

    def append(self, data):
        ticket = Ticket(data["base"],data["id"])
        if type(ticket.identity) is not int or not 0 < ticket.identity < 2**31:
            raise ValueError("Invalid request")
        words = [24, *row_words(self.view, data["values"])]
        if ticket.matches(self.view):
            if not self.view["rows"] or row_words(self.view,self.view["rows"][-1]) != words[1:]:
                raise Superseded
            return
        if ticket.base != self.view["revision"]:
            raise Superseded
        before = self.view
        draft = Draft(self.machine, ticket, threading.Event())
        try:
            draft.stage(words)
            self.view = draft.commit()
        except Refused:
            draft.abort()
            raise
        except (OSError,ValueError,ProtocolError,Uncertain) as exc:
            self.failure(Uncertain())
            raise Uncertain from exc
        effects = describe_change(before,self.view)
        ran = any(f["event"] == 1 for f in before["functions"])
        self.trace.append({"kind":"materialized" if ran else "guest", "action":words,
                           "effects":effects, "elapsed_ms":self.machine.elapsed[-2]})
        self.emit(Wake.ARRIVAL,len(self.view["rows"]))
        self.note("Saved.\n" + "\n".join(effects))

    def background(self):
        while not self.shutdown.wait(.25):
            with self.guard:
                if not self.connected or self.status != "idle" or self.deliveries >= 32:
                    continue
                if time.monotonic() >= self.next_timer:
                    self.next_timer = time.monotonic()+15
                    if len(self.inbox.pending) < 60:
                        self.emit(Wake.TIMER, int(time.time()))
                item = self.inbox.take(0)
                if item:
                    target, event = item
                    self.deliveries += 1
                    self.launch(lambda signal, t=target, e=event: self.on_event(signal, t, e), "reacting")

    def on_event(self, signal, target, event):
        policy = Decision(self.primary, signal, remaining=8, fallback=self.reasoning, trace=self.trace)
        with self.guard:
            if signal.is_set():
                return
            watch = self.watch
            if target == 0:
                if not watch:
                    raise Superseded
                self.watch = None
        outcome = react(self.machine, policy, target, event, self.capacity, self.activity,
                        temporary=watch if target == 0 else None)
        with self.guard:
            if signal.is_set():
                return
            if outcome.op == NOTIFY:
                self.note(f"Update: {outcome.value}")
            if outcome.op == 33:
                worker = next(w for w in self.machine.workers(self.view["revision"]) if w.handle == outcome.handle)
                if worker.phase in ("done", "failed"):
                    self.emit(Wake.COMPLETION if not worker.error else Wake.FAILURE, worker.value)
            self.trace.append({"kind": "reaction", "event": event.kind.name, "effect": NAMES[outcome.op]})
            self.status = "idle"

    def act(self, data):
        with self.guard:
            op = data["op"]
            if op == "shutdown":
                self.shutdown.set()
                self.stop()
                return
            if self.status == "uncertain":
                raise Uncertain
            self.error = ""
            if op in ("interrupt", "disconnect"):
                self.stop()
                if op == "disconnect":
                    self.connected = False
                self.note("Intelligence disconnected." if op == "disconnect" else "Stopped.")
                return
            if op == "commit":
                try:
                    self.admit(Ticket(data["base"], data["id"]))
                except (Uncertain, Refused, ProtocolError) as error:
                    self.failure(error)
                return
            if self.status == "reacting" and op in ("message", "activity", "capacity"):
                self.stop()
            if self.status != "idle":
                raise Superseded
            self.update()
            rev = self.view["revision"]
            if op == "connect":
                self.launch(self.connect, "connecting")
            elif op == "message":
                text = data["text"].strip()
                ticket = Ticket(data["base"], data["id"])
                if ticket.matches(self.view) or ticket == self.claim:
                    return
                if not self.connected or not text or len(text) > 1024 or rev != ticket.base:
                    raise Superseded
                if type(ticket.identity) is not int or not 0 < ticket.identity < 2**31:
                    raise ValueError("Invalid request")
                self.claim = ticket
                self.note(text, "user")
                self.launch(lambda signal: self.infer(signal, text, ticket), "thinking")
            elif op == "point":
                self.point = None if data["handle"] is None else int(data["handle"])
            elif op == "activity" and data["value"] in ("idle", "busy"):
                self.activity = data["value"]
                self.emit(Wake.ACTIVITY, int(self.activity == "busy"))
            elif op == "capacity" and type(data["value"]) is int and data["value"] in (0, 1, 2):
                self.capacity = data["value"]
                self.emit(Wake.RESOURCE, self.capacity)
            elif op == "append":
                self.append(data)
            elif op in ("undo", "invoke"):
                if data["base"] != rev:
                    raise Superseded
                if op == "undo":
                    words = [4, rev, 0]
                else:
                    words = [7, rev, 0, data["handle"]]
                before = self.view
                self.view = self.machine.request(words)
                effects = describe_change(before, self.view)
                self.trace.append({"kind": "materialized" if op == "invoke" else "guest",
                                   "action": words, "effects": effects, "elapsed_ms": self.machine.elapsed[-2]})
                if op == "invoke":
                    fn = next(f for f in self.view["functions"] if f["id"] == data["handle"])
                    effects = [render({"name": fn["name"], "value": fn["result"]})]
                self.note(("Undone." if op == "undo" else "Ran.") +
                          "\n" + "\n".join(effects))
            else:
                raise ValueError("Invalid operation")
            del self.trace[:-512]
