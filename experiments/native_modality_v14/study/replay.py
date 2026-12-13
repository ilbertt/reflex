"""Compare archived evidence, fresh UART sessions, snapshots and boot media."""
import argparse
import hashlib
import json
from pathlib import Path

from .guest import BUDGETS, comparable, jobs, path, read
from .verifier import verify


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def load(file):
    return json.loads(file.read_text())


def archive_check(old, rebuilt):
    assert load(old/"summary.json") == load(rebuilt/"summary.json"), "archived study summary changed"
    assert read(old/"detail.json.gz") == read(rebuilt/"detail.json.gz"), "archived stage scores changed"


def compare_studies(data, fresh, direct_hash):
    exact = 0
    timed = []
    isolation = load(fresh/"study/wall-isolation.json")
    assert isolation["exit"] == 0 and isolation["invalid_reason"] is None
    assert isolation["before"] == isolation["after"] == 0
    assert isolation["max_qemu"] <= 1 and not isolation["over_one"]
    for budget in BUDGETS:
        for spec in jobs(budget):
            a,b = (read(path(base/"study",spec)) for base in (data,fresh))
            assert a["spec"] == b["spec"] == spec and a["trace"] == b["trace"] == 0
            assert a["image_sha256"] == b["image_sha256"] == direct_hash
            old,new = verify(a),verify(b)
            if budget == "exec":
                assert comparable(a) == comparable(b), ("execution divergence",spec)
                for k,stage in old["stages"].items():
                    other = new["stages"][k]
                    for stat in ("correct","chosen","prior_matches","exposed","output_calls","retests"):
                        assert stage[stat] == other[stat],(spec,k,stat)
                exact += len(old["stages"])
            else:
                for k,stage in old["stages"].items():
                    other = new["stages"][k]
                    timed.append(dict(**spec,stage=k,
                        selection_changed=stage["chosen"] != other["chosen"],
                        status_changed=any(stage[f] != other[f] for f in ("correct","installed","reused")),
                        old_ms=stage["cost"]["active_ms"], new_ms=other["cost"]["active_ms"],
                        old_executions=stage["cost"]["executions"], new_executions=other["cost"]["executions"]))
    return dict(exact_exec_transactions=exact,wall_transactions=len(timed),
                wall_status_changes=sum(s["status_changed"] for s in timed),
                wall_selection_index_changes=sum(s["selection_changed"] for s in timed),wall=timed)


def workflows(data, runs, release):
    from ..machine.workflow import evaluate
    machine = runs/"machine"
    checks = {}
    for test in ("protection","fixture"):
        row = load(machine/f"{test}.json")
        assert row["fixture"] == (test=="fixture")
        assert row["checks"] and all(c["passed"] for c in row["checks"])
        assert row["checks"] == load(data/"machine"/f"{test}.json")["checks"]
        checks[test] = len(row["checks"])
    for kind,filename in (("direct","reflex-v14.elf"),("uefi","reflex-v14-uefi.img")):
        image_hash = digest(release/filename)
        for flow in ("expenses","inventory"):
            script = data/"machine"/"scripts"/f"{flow}.script.json"
            base = machine/kind
            actual = load(base/f"{flow}.json")
            assert actual["completed"] and actual["firmware"] == (kind == "uefi")
            assert not actual["physical"] and actual["image_sha256"] == image_hash
            assert len(actual["boots"]) == 2 and actual["boots"][0]["pid"] != actual["boots"][1]["pid"]
            for boot in actual["boots"]:
                cmd = boot["command"]
                assert cmd[cmd.index("-nic")+1] == "none"
                assert ("-kernel" in cmd) == (kind == "direct")
            assert digest(base/f"{flow}.snapshot") == actual["snapshot_sha256"]
            assert digest(script) == actual["script_sha256"]
            expected = load(data/"machine"/kind/f"{flow}.json")
            evaluate(flow,actual)
            for k in ("events","restored_values","questions","installations","compact","foundation",
                      "policy_scores","candidate_executions","cell_executions","snapshot_sha256",
                      "snapshot_bytes","script_sha256","image_sha256"):
                assert actual[k] == expected[k],(kind,flow,k)
            times = [boot["boot_ns"]/1e6 for boot in actual["boots"]]
            assert all(t > 0 for t in times)
            checks[kind+"_"+flow] = dict(restored_values=actual["restored_values"],
                cold_boot_ms=times[0],restart_boot_ms=times[1],snapshot_bytes=actual["snapshot_bytes"])
    return checks


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Python assertions must be enabled")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("host","verify"))
    for name in ("data","release","out"):
        p.add_argument("--"+name,required=True,type=Path)
    opt = p.parse_args()
    evidence = opt.data if opt.mode == "host" else opt.out
    receipt = dict(workspace=workflows(opt.data,evidence,opt.release))
    image_hash = digest(opt.release/"reflex-v14.elf")
    assert load(opt.out/"study"/"summary.json")["image_sha256"] == image_hash
    if opt.mode == "host":
        archive_check(opt.data/"study",opt.out/"study")
        receipt["archived_study_verified"] = True
    else:
        receipt.update(compare_studies(opt.data,opt.out,image_hash))
    (opt.out/"comparison.json").write_text(json.dumps(receipt,sort_keys=True,indent=2)+"\n")
    print({k:v for k,v in receipt.items() if k != "wall"})
