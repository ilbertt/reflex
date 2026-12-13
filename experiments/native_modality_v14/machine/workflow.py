"""Two independent operator dialogues. Pilot answers only solicited probes.
Sealed replay supplies fixed UART inputs, then carries opaque guest storage."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

from .transport import FirmwareTerminal, Terminal, restore, save
from .verify import select


def checked(n):
    if -(1<<31) <= n < 1<<31:
        return n
    raise OverflowError


def reply(goal, q):
    """Simulated operator for the development run only."""
    def value(x, y, acc):
        if goal == "amount": return checked(x*y)
        if goal == "movement": return checked(x-y)
        if goal == "claims": return checked(acc+checked(x*y))
        if goal == "balance": return checked(acc+checked(x-y))
        if goal == "gross": return checked(acc+x)
        if goal == "add": return checked(x+y)
        raise ValueError(goal)

    _, x, y, acc, prior, kind, nxt = q
    try:
        v = value(x,y,acc)
        return str(value(nxt,y,v if kind == 1 else acc) if kind else v)
    except OverflowError:
        return "overflow"


class Dialogue:
    def __init__(self, t):
        self.t = t
        self.steps = []

    def send(self, line, status=0):
        rows = self.t.request(line)
        self.steps.append(line)
        if select(rows,"DONE")[0][0] != status:
            raise AssertionError((line, rows[-10:]))
        return rows

    def request(self, slot, prompt, goal, reject=False):
        self.send(f"/use {slot}")
        rows = self.send(prompt)
        while questions := select(rows, "QUESTION"):
            rows = self.send("/answer " + reply(goal, questions[0]))
        assert select(rows, "READY"), rows[-8:]
        rows = self.send("/confirm", 7 if reject else 0)
        assert select(rows, "EDIT_REJECTED" if reject else "INSTALL"), rows[-8:]
        self.send("/memory")
        if reject:
            self.send("/cancel")

    def initialize(self):
        for line in ("/reset", "/inspect", "/synth 2", "/guide 1", "/seed 0",
                     "/compact 1", "/memo 2", "/ask 3", "/limits 8192 0"):
            self.send(line)


def expenses(d):
    """Cents, day ordinal, binary category (0 personal or 1 reimbursable)."""
    d.initialize()
    send = d.send
    for cmd in ("/table 0 2 3 4", "/import 0 1 2 3 4 3", "/entry 0 1250 41 1",
                "/entry 0 975 42 0", "/entry 0 -200 43 1", "/commit-table 0",
                "/export 0", "/project 0 0 0 2"):
        send(cmd)
    d.request(0, "Multiply the two inputs.", "amount")
    send("/memo 4")
    text = "Keep a running total by adding the product of the two readings to the accumulator."
    d.request(1, text, "claims")
    assert select(send(text), "REUSE")
    send("/bind 0 0 1 -1 0 0")
    send("/preview 0")
    send("/accept 0 1250", 7)  # Deliberately omit the credit, then correct it.
    send("/accept 0 1050")
    send("/onappend 0")
    send("/row 0 425 44 1")
    send("/memo 2")
    d.request(2, "Keep a running total by adding the incoming x to the accumulator.", "gross")
    # Change the report to all expenses, undo once, then retain that edit.
    send("/bind 0 0 2 -1 0 0")
    send("/accept 0 2450")
    send("/undo-cell 0")
    send("/eval 0")
    send("/bind 0 0 2 -1 0 0")
    send("/accept 0 2450")
    send("/onappend 0")
    # Reuse the mask as a nonzero gate, keeping a second, selected report.
    send("/bind 1 0 2 0 0 0")
    send("/accept 1 1475")
    send("/onappend 1")
    # An incompatible change to the shared object must leave both reports safe.
    d.request(0, "/replace Add the two input numbers.", "add", reject=True)
    send("/eval 0")
    send("/eval 1")
    send("/use 1")
    send("/memory")
    send("/cell 0")
    send("/cell 1")
    send("/export 0")
    return ["/export 0", "/use 1", "/memory", "/cell 0", "/cell 1",
            "/row 0 699 45 0", "/row 0 150 46 1", "/eval 0", "/eval 1", "/export 0"]


def inventory(d):
    """Single SKU, daily shipments. Day ordinal, units dispatched, units received."""
    d.initialize()
    send = d.send
    for cmd in ("/table 2 3 1 1", "/row 2 100 0 40", "/row 2 101 7 0",
                "/row 2 102 9 2", "/project 2 1 2 1", "/export 2"):
        send(cmd)
    d.request(0, "Subtract the second input from the first.", "movement")
    send("/memo 4")
    d.request(1, "Add the difference between the two readings to the accumulator.", "balance")
    send("/bind 2 1 1 -1 0 0")
    send("/preview 2")
    send("/accept 2 26")
    send("/onappend 2")
    send("/row 2 103 11 4")
    send("/cell 2")
    # Backfill a missing shipment in one import with one notification.
    for cmd in ("/import 2 5 3 1 1 5", "/entry 2 100 0 40", "/entry 2 101 7 0",
                "/entry 2 102 9 2", "/entry 2 102 0 5", "/entry 2 103 11 4",
                "/export 2", "/commit-table 2", "/eval 2", "/export 2"):
        send(cmd)
    return ["/get 1", "/cell 2", "/row 2 104 8 3", "/eval 2", "/export 2"]


def evaluate(name, report):
    guest = [[e["line"] for e in part["trace"] if e["direction"]=="guest"]
             for part in report["boots"]]
    before, after = guest
    rows = before + after
    assert not select(after, "GENERATE") and not select(after,"ACTION_COUNTS")
    assert select(after, "RESTORED") and select(before,"COMPOSITION")
    assert any(r[0]==12 and r[1]==0 for r in select(before,"OP_ROW"))
    assert any(r[1]==1 for r in select(before,"INSTALL"))
    assert all(c[1] in range(1,14) for c in select(rows,"CANDIDATE"))
    events = [[v[0],v[2],v[3]] for v in select(rows, "CELL_EVENT")]
    values = [[v[0],v[2],v[3]] for v in select(after, "CELL_RESULT")]
    if name == "expenses":
        assert events == [[0,0,1475],[0,0,3149],[1,0,1475],[0,0,3299],[1,0,1625]], events
        assert values == [[0,0,3299],[1,0,1625]], values
        assert select(before, "CELL_COUNTEREXAMPLE") and select(before,"EDIT_REJECTED")
        assert select(after,"ENTRY")[-6:] == [[1250,41,1],[975,42,0],[-200,43,1],
                                             [425,44,1],[699,45,0],[150,46,1]]
    else:
        assert events == [[2,0,19],[2,0,24],[2,0,19]], events
        assert values == [[2,0,19]], values
        assert select(after,"ENTRY") == [[100,0,40],[101,7,0],[102,9,2],
                                         [102,0,5],[103,11,4],[104,8,3]]
    report.update(events=events, restored_values=values, questions=len(select(rows,"QUESTION")),
                  installations=select(rows,"INSTALL"), compact=sum(v[3] for v in select(rows,"GENERATE")),
                  foundation=sum(v[4] for v in select(rows,"GENERATE")),
                  policy_scores=sum(v[0] for v in select(rows,"ACTION_COUNTS")),
                  candidate_executions=sum(v[0] for v in select(rows,"BUDGET_WORK")),
                  cell_executions=len(events)+len(select(rows,"CELL_RESULT")),
                  completed=True)


def guest(image, firmware, tmp):
    if not firmware:
        return Terminal(image)
    nv = Path(tmp)/"vars.fd"
    shutil.copyfile(firmware/"edk2-i386-vars.fd", nv)
    return FirmwareTerminal(image.resolve(), firmware.resolve(), nv)


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def run(name, image, out, scripts, firmware, image_sha):
    script = (scripts or out)/f"{name}.script.json"
    if not scripts:
        with Terminal(image) as t:
            d = Dialogue(t)
            try:
                tail = {"expenses":expenses,"inventory":inventory}[name](d)
                script.write_text(json.dumps({"before":d.steps,"after":tail},indent=2)+"\n")
            finally:
                (out/f"{name}.pilot.json").write_text(json.dumps(t.transcript)+"\n")
    steps = json.loads(script.read_text())
    report = dict(completed=False, firmware=bool(firmware), physical=False, boots=[],
                  operator_commands=sum(map(len, steps.values())), image_sha256=image_sha,
                  script_sha256=digest(script.read_bytes()))
    try:
        for i, stage in enumerate(("before","after")):
            with tempfile.TemporaryDirectory() as tmp, guest(image, firmware, tmp) as t:
                report["boots"].append(dict(trace=t.transcript,boot_ns=t.boot_ns,
                        cycles_per_ms=t.cycles_per_ms,command=t.command,pid=t.process.pid))
                if i:
                    assert t.process.pid!=previous.pid and previous.poll() is not None
                    assert select(restore(t, blob), "RESTORED")
                    assert save(t)==blob
                for text in steps[stage]:
                    rows=t.request(text)
                    if select(rows,"DONE")[0][0] and not (select(rows,"CELL_COUNTEREXAMPLE") or
                                                         select(rows,"EDIT_REJECTED")):
                        raise AssertionError((text, rows[-8:]))
                if not i:
                    blob=save(t)
                    previous=t.process
                    (out/f"{name}.snapshot").write_bytes(blob)
                    report.update(snapshot_sha256=digest(blob),snapshot_bytes=len(blob))
        evaluate(name, report)
    finally:
        (out/f"{name}.json").write_text(json.dumps(report)+"\n")
    print(name, "cold restart", report["restored_values"], flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--flow",choices=("expenses","inventory","both"),default="both")
    p.add_argument("--scripts",type=Path)
    p.add_argument("--firmware-dir",type=Path)
    args=p.parse_args()
    if args.firmware_dir and not args.scripts:
        p.error("use fixed pilot scripts for firmware replay")
    args.out.mkdir(exist_ok=True,parents=True)
    sha=hashlib.sha256()
    with args.image.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            sha.update(chunk)
    failed=[]
    for name in (("expenses","inventory") if args.flow=="both" else (args.flow,)):
        try:
            run(name,args.image,args.out,args.scripts,args.firmware_dir,sha.hexdigest())
        except Exception as e:
            print(name,repr(e),flush=True)
            failed.append(name)
    if failed:
        raise SystemExit(f"Failed workflows {failed}")
