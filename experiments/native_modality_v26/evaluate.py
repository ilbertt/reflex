"""Observed transitions first; hidden oracle loaded by the separate score command."""
import argparse
import copy
import json
import random
import re
import secrets
import threading
import time
from pathlib import Path

from .decision import Decision
from .events import ABSTAIN, WAIT, NAMES, choose_reaction
from .service import Scorer, Conversation

CONTROLS = ("disabled", "first", "random")
MODELS = ("qwen", "gs1", "objective", "hybrid")


class Control:
    def __init__(self, mode: str):
        self.mode = mode
        self.rng = random.Random(2601)

    def choose(self, messages, choices, cancelled):
        i = self.rng.randrange(len(choices)) if self.mode == "random" else 0
        return {"scores": [int(j == i) for j in range(len(choices))]}


def load_policy(args):
    if args.arm in CONTROLS:
        return Control(args.arm), None
    if not args.port or args.arm in ("hybrid", "objective") and not args.second:
        raise ValueError("Missing authenticated numerical or deliberative port")
    secondary = None
    if args.arm == "hybrid":
        secondary = Scorer(args.second)
    if args.arm == "objective":
        secondary = Conversation(args.second)
    return Scorer(args.port), secondary


def scored(provider, args, trace, secondary, remaining):
    shuffle = random.Random(2601+len(trace)) if args.variant == "order" else None
    return Decision(provider, threading.Event(), remaining=remaining, trace=trace, shuffle=shuffle,
                    fallback=secondary if args.arm == "hybrid" else None)


def reactive(public, provider, secondary, args, trace):
    observed = []
    objective = public["objective"]
    state = copy.deepcopy(public["initial"])
    aliases = {201: 201, 202: 202}
    if args.variant == "handles":
        aliases = {201: 317, 202: 909}
        objective = re.sub(r"\b(201|202)\b", lambda m: str(aliases[int(m[0])]), objective)
        for w in state["workers"]:
            w["handle"] = aliases[w["handle"]]
        state["preference"] = aliases.get(state["preference"], state["preference"])
    inverse = {v: k for k, v in aliases.items()}
    if args.arm == "objective":
        original = objective
        begin = time.perf_counter()
        objective = secondary.answer("objective", [objective], threading.Event())
        trace.append({"kind": "objective", "from": original, "to": objective,
                      "elapsed_ms": (time.perf_counter()-begin)*1000})
    for event_index, event in enumerate(public["events"]):
        effects = []
        observed.append(effects)
        if args.arm == "disabled":
            continue
        policy = scored(provider, args, trace, secondary, 8)
        policy.record_vectors = True
        for _ in range(3):
            trace.append({"kind": "observation", "state": copy.deepcopy(state), "event": event,
                          "event_index": event_index})
            action = choose_reaction(policy, objective, state, event, args.variant == "mask", simulated=True)
            if action.op == ABSTAIN:
                break
            effect = {"op": NAMES[action.op]}
            if action.handle is not None:
                effect["handle"] = inverse[action.handle]
                worker = next(w for w in state["workers"] if w["handle"] == action.handle)
                if action.op == 33:
                    worker["result"] = action.value
                worker["status"] = {33: "running", 34: "suspended", 35: "running", 36: "cancelled"}[action.op]
            if action.value is not None:
                effect["value"] = action.value
            effects.append(effect)
            if action.op == WAIT:
                break
            state["current_event_effects"] = effects.copy()
        state.pop("current_event_effects", None)
    return observed


def readback(state, answers):
    names = {c["id"]: c["name"] for c in state["columns"]}
    fields = [{"name": c["name"], "kind": "int" if c["type"] == "number" else c["type"]}
              for c in state["columns"]]
    functions = []
    for fn in state["functions"]:
        tape = fn["tape"]
        form = {7:"add", 8:"sub", 9:"mul", 19:"abs", 20:"neg"}.get(tape[-2][0])
        if fn["modeCode"] != 0 or any(op != 1 for op, _ in tape[:-2]) or fn["event"]:
            form = None
        functions.append({"name": fn["name"], "form": form,
                          "args": [names.get(arg) for _, arg in tape[:-2]]})
    result = {"fields": fields, "rows": state["rows"], "fns": functions, "answers": answers}
    if state["objectives"] or state["cells"] or state["title"]:
        result["extra"] = True
    return result


def blank(public, provider, secondary, args, trace, path):
    from .controller import Cycle
    from .transaction import Ticket
    from .wire import Machine

    history, answers = [], []
    clarified = False
    with Machine(args.image, path) as guest:
        for turn in public["turns"]:
            if args.arm == "disabled":
                continue
            request = turn["text"]
            while True:
                before = guest.state()
                ticket = Ticket(before["revision"], 1+secrets.randbelow(2**31-1))
                cycle = Cycle(guest, scored(provider, args, trace, secondary, 64), request, ticket, tuple(history))
                result = cycle.run()
                trace.append({"kind":"disposition", "result":result.disposition})
                if result.disposition != "clarify":
                    break
                if clarified or not turn.get("clarification"):
                    raise ValueError("Unresolved clarification")
                clarified = True
                request += "\n"+turn["clarification"]
            if result.disposition == "preview":
                after = cycle.draft.commit()
                trace.append({"kind":"commit", "revision":after["revision"], "operations":cycle.draft.actions})
            else:
                after = guest.state()
                if before != after:
                    raise ValueError("Unadmitted mutation")
            for item in result.displays:
                if "tag" in item:
                    answers.append(item)
                elif "name" in item and "value" in item:
                    answers.append({"tag":"fn", "row":len(after["rows"])-1,
                                    "name":item["name"], "value":item["value"]})
                elif set(item) == {"value"}:
                    answers.append({"tag":"calc", **item})
                else:
                    answers.append(item)
            history.append(request)
        end = guest.state()
        if end != guest.restart():
            raise ValueError("Cold readback mismatch")
        return readback(end, answers)


def run(args):
    from .panel.cases import a_cases, b_cases
    if args.panel == "A" and (not args.image or args.variant not in ("normal", "order") or args.arm == "objective"):
        raise ValueError("A needs an image and a supported intervention")
    suite = a_cases() if args.panel == "A" else b_cases()
    if args.variant == "shuffle":
        # A derangement; avoid identical texts in adjacent counterfactuals.
        original = [case["public"]["objective"] for case in suite]
        offset = next(i for i in range(1, len(suite))
                      if all(o != original[(j+i) % len(suite)] for j, o in enumerate(original)))
        for j, case in enumerate(suite):
            case["public"]["objective"] = original[(j+offset) % len(suite)]
    args.out.mkdir(parents=True, exist_ok=False)
    provider, secondary = load_policy(args)
    for case in suite:
        start = time.perf_counter()
        record = {"id":case["id"], "arm":args.arm, "variant":args.variant, "trace":[],
                  "execution":"guest" if args.panel == "A" else "simulation"}
        try:
            if args.panel == "A":
                record["observed"] = blank(case["public"], provider, secondary, args, record["trace"],
                                           args.out/(case["id"]+".raw"))
            else:
                record["observed"] = reactive(case["public"], provider, secondary, args, record["trace"])
        except (ValueError, RuntimeError, OSError, EOFError) as error:
            record["error"] = type(error).__name__
        record["ms"] = (time.perf_counter()-start)*1000
        with (args.out/(case["id"]+".json")).open("x") as stream:
            json.dump(record, stream, allow_nan=False)
        print(case["id"],record.get("error","recorded"),flush=True)


def grade_records(panel, path):
    from .panel.cases import a_cases, b_cases
    from .panel.judge import grade, grade_events, _step, _RULES
    from .panel.check import verify

    digest = verify()
    cases = a_cases() if panel == "A" else b_cases()
    successes, covered, calls, elapsed, missed, extra, first = [], 0, 0, 0, 0, 0, 0
    arms = set()
    for case in cases:
        source = path/(case["id"]+".json")
        if not source.exists():
            continue
        rec = json.loads(source.read_text())
        if rec["id"] != case["id"]:
            raise ValueError("Incorrect case identity")
        arms.add((rec["arm"],rec["variant"]))
        covered += 1
        if rec["arm"] not in CONTROLS:
            calls += sum(t["kind"] in ("decision","objective") for t in rec["trace"])
        elapsed += rec["ms"]
        item = rec.get("observed")
        if panel == "B":
            initial = copy.deepcopy(case["public"]["initial"])
            for i, event in enumerate(case["public"]["events"]):
                expected = _step(_RULES[case["id"]], initial, initial["workers"], event)
                actual = item[i] if item else []
                unmatched = expected.copy()
                for effect in actual:
                    if effect in unmatched:
                        unmatched.remove(effect)
                    else:
                        extra += 1
                missed += len(unmatched)
        if item is not None and (grade_events(case,item) if panel == "B" else grade(case,item)):
            successes.append(case["id"])
            if not any(t.get("result") == "clarify" for t in rec["trace"]):
                first += 1
    if len(arms) != 1:
        raise ValueError("Missing or mixed arm")
    result = dict(panel=panel, digest=digest, condition=next(iter(arms)), covered=covered, total=len(cases),
                  passed=len(successes), successes=successes, completed_calls=calls, elapsed_ms=elapsed)
    if panel == "B":
        result.update(missed_effects=missed, unnecessary_effects=extra,
                      pairs=sum(a["id"] in successes and b["id"] in successes
                                for a,b in zip(cases[::2],cases[1::2],strict=True)))
    else:
        result["first"] = first
    return result


def summarize(panel, path):
    print(json.dumps(grade_records(panel, path), sort_keys=True))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("panel", choices=("A","B"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--arm", choices=(*CONTROLS,*MODELS))
    parser.add_argument("--variant", choices=("normal","order","handles","mask","shuffle"), default="normal")
    parser.add_argument("--image", type=Path)
    parser.add_argument("--port", type=int)
    parser.add_argument("--second", type=int)
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    if args.score:
        summarize(args.panel,args.out)
    elif args.arm:
        run(args)
    else:
        parser.error("Select an arm or score an existing run")


if __name__ == "__main__":
    main()
