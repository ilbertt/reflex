"""Fresh, paired wording and surgical oracle interventions on the frozen v6 selection."""
import argparse
import gzip
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import torch

from experiments.native_modality_v6 import scheduler, suite
from experiments.native_modality_v6.schedule_abi import A, Op

# (packet position, expected instruction) in the published v6 SSA program.
SLOTS = {
    "preferred_class": (2, Op.CONST),
    "resource_field": (4, Op.FIELD),
    "threshold": (5, Op.CONST),
    "retry_limit": (12, Op.CONST),
}


def replace_fields(packets, teacher, intervention):
    result = [list(row) for row in packets]
    for name in intervention:
        if name == "events":
            # Preserve the emitted transaction, including any malformed/missing commit.
            positions = [i for i, p in enumerate(result) if p and p[0] == A.BIND]
            insert = next((i for i,p in enumerate(result) if p and p[0] in (A.BIND,A.COMMIT)), len(result))
            result = [p for i,p in enumerate(result) if i not in positions]
            result[insert:insert] = [list(p) for p in teacher if p[0] == A.BIND]
        elif name == "revision":
            if not result or len(result[0]) != 2 or result[0][0] != A.BEGIN:
                return None
            result[0][1] = teacher[0][1]
        else:
            index, op = SLOTS[name]
            if len(result) <= index or len(result[index]) != 3 or result[index][:2] != [A.ADD, op]:
                return None
            assert teacher[index][:2] == (A.ADD, op) or list(teacher[index][:2]) == [A.ADD, op]
            result[index][2] = int(teacher[index][2])
    return result


def score(case, packets):
    result = suite.check(case, packets)
    return {key: result[key] for key in ("success", "published", "event_exact", "eligibility_exact", "rank_exact", "retry_exact")}


def evaluate(models):
    selected = json.loads((models / "selection.json").read_text())["selected"]
    assert selected == "typed-42"
    emit = scheduler.load_emitter(models / selected)
    with gzip.open(models / selected / "records.json.gz", "rt") as stream:
        old = {r["id"]:r["packets"] for r in json.load(stream)}
    groups = {key:[key] for key in (*SLOTS, "events", "revision")}
    groups.update(body_operands=list(SLOTS), all_operands=[*SLOTS, "revision", "events"])
    rows = []
    summary = {}
    for split in ("test", "live"):
        cases = suite.cases(split)
        for wording in ("original", "canonical"):
            counts = Counter()
            for c in cases:
                prompt = c.prompt if wording == "original" else ("Change the installed rule. " if c.revision else "") + suite.wording(c.law, 0)
                p,_ = emit(prompt, suite.catalog(c), c.revision)
                if wording == "original":
                    assert p == old[c.id]
                teacher = suite.teacher(c)
                base = score(c,p)
                counts.update({k:int(v) for k,v in base.items()})
                fixes = {}
                for name, mask in groups.items():
                    patched = replace_fields(p,teacher,mask)
                    verdict = None if patched is None else score(c,patched)["success"]
                    fixes[name] = verdict
                    counts["applicable_" + name] += int(verdict is not None)
                    counts["pass_after_" + name] += int(verdict is True)
                rows.append(dict(id=c.id, split=split, wording=wording, cohort=c.cohort,
                                 prompt=prompt, revision=c.revision, packets=p, base=base, interventions=fixes))
            summary[f"{split}_{wording}"] = dict(n=len(cases), **counts)
    by_id = {}
    for r in rows:
        by_id.setdefault(r["id"],[]).append(r)
    wording_effect = Counter()
    for a,b in by_id.values():
        effect = ("pass" if a["base"]["success"] else "fail") + "_to_" + ("pass" if b["base"]["success"] else "fail")
        wording_effect[a["split"] + "_" + effect] += 1
    return dict(adapter=selected, matched_archived_original=len(by_id), cells=summary,
                paired_wording=dict(wording_effect), probes_per_score=504), rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models",type=Path,required=True)
    parser.add_argument("--summary",type=Path,required=True)
    parser.add_argument("--records",type=Path,required=True)
    a=parser.parse_args()
    torch.set_num_threads(1)
    summary, rows=evaluate(a.models)
    a.summary.write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n")
    a.records.write_text(json.dumps(rows,sort_keys=True)+"\n")


if __name__ == "__main__":
    main()
