"""Reconstruct the synthetic corpus and independently score every reference trajectory."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from . import cases, layout, library_handles, teacher, build, checked, verify
from .. import storage as vm


def digest(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), default=lambda b: b.hex()).encode()
    return hashlib.sha256(encoded).hexdigest()


def correction(case, memory=False):
    """Collect the numeric stale-revision status and verified recovery on an unmodified case."""
    session = build(case, memory)
    actions = teacher(case, memory)
    last_save = actions[-2]
    assert last_save[0] == vm.SAVE
    checked(session, actions[:-2])
    before = session.dump()
    rejected = (vm.SAVE, last_save[1], last_save[2]+2)
    status = session.step(rejected)
    if status != (vm.REVISION,) or session.dump() != before:
        raise AssertionError("incorrect stale-write isolation")
    correction_status = session.step(last_save)
    activation_status = session.step(actions[-1])
    if correction_status[0] or activation_status[0] or not verify(case, session)["success"]:
        raise AssertionError("recovery failed")
    return {"failed_action":rejected, "reply":status, "corrected_action":last_save,
            "corrected_reply":correction_status, "activation":actions[-1], "activation_reply":activation_status}


def audit(raw_path=None):
    rows = {s: cases(s) for s in ("train","validation","test")}
    owners = {}
    seen_layouts = set()
    seen_payloads = set()
    result = {}
    train_support = {r.law for r in rows["train"]}
    prompts = {r.prompt for r in rows["train"]}
    details = []
    for split, panel in rows.items():
        by_cohort = Counter()
        for case in panel:
            initial, arrivals = layout(case)
            key = digest([initial,arrivals])
            case_payloads = {digest(f["content"]) for f in [*initial,*arrivals]}
            assert case.key not in owners and key not in seen_layouts and not case_payloads & seen_payloads
            owners[case.key] = split
            seen_layouts.add(key)
            seen_payloads.update(case_payloads)
            if case.cohort == "independent_wording":
                assert case.prompt not in prompts
            if case.cohort in ("composition","unfamiliar"):
                assert case.law not in train_support and case.prompt not in prompts
            record = {"id":case.key,"seed":case.seed,"prompt":case.prompt,"law":case.law,"previous":case.previous,
                      "cohort":case.cohort,"deep":case.deep,"layout_sha256":key,"layout":initial,"arrivals":arrivals,
                      "library_handles":library_handles(case),"trajectories":[]}
            for mem in (False,True):
                device = build(case,mem)
                actions = teacher(case,mem)
                trace = []
                for action in actions:
                    reply = device.step(action)
                    trace.append((action,reply))
                    if reply[0]:
                        raise AssertionError((case.key, action, reply))
                score = verify(case,device)
                assert score["success"], (case.key, score)
                record["trajectories"].append({"memory":mem,"steps":trace,"verification":score,
                                               "correction":correction(case,mem)})
            by_cohort[case.cohort] += 1
            details.append(record)
        result[split] = {"cases":len(panel),"cohorts":dict(by_cohort),"law_counts":dict(Counter(c.law for c in panel)),
                         "prompt_count":len({c.prompt for c in panel}),
                         "layout_count":len(panel),"row_ids_sha256":digest(sorted(c.key for c in panel))}
    held = {r.law for r in rows["test"]} - train_support
    summary = {"splits":result,"train_laws":sorted(train_support),"untrained_laws":sorted(held),
               "training_test_shared_prompt_count":len(prompts & {c.prompt for c in rows["test"]}),
               "train_test_shared_independent_wordings":0,"cross_case_identical_layouts":0,
               "cross_case_identical_payloads":0,"forms":["expanded","discovered-memory"],
               "successful_teacher_trajectories":2*len(details),"verified_stale_revision_corrections":2*len(details),
               "raw_sha256":digest(details),"independent_wording_author":"Kimi K3.1 Pro, tools disabled; two texts per law",
               "coverage_note":"Familiar, layout, and some edit cases intentionally reuse training request wording and executable laws. The independent panel has ten new requests covering five seen laws."}
    if raw_path:
        Path(raw_path).write_text(json.dumps(details, sort_keys=True, separators=(",",":"), default=lambda b:b.hex())+"\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out",type=Path)
    parser.add_argument("--records",type=Path)
    args = parser.parse_args()
    output = json.dumps(audit(args.records),indent=2,sort_keys=True)+"\n"
    if args.out:
        args.out.write_text(output)
    print(output, end="")
