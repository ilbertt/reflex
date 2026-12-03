"""Blindness controls for the frozen v4 verifier, using plausible incorrect siblings."""
import argparse
from collections import Counter
import json
from pathlib import Path
from . import cases, teacher, build, checked, audit_state, verify, block
from .. import storage as vm


def substitution(case):
    programs = []
    for packet in teacher(case):
        if packet[:2] == (vm.APPEND, vm.META):
            src = packet[2]
            fields = {
                "project": {vm.PROJECT: vm.DATE},
                "date": {vm.DATE: vm.EXT},
                "type": {vm.EXT: vm.PROJECT},
                "rename": {vm.PROJECT: vm.EXT},
                "nested_project_date": {vm.PROJECT: vm.DATE, vm.DATE: vm.PROJECT},
                "group_rename": {vm.PROJECT: vm.EXT},
            }
            packet = (*packet[:2], fields.get(case.law,{}).get(src,src))
        if case.law in ("duplicates", "versions") and packet[:2] == (vm.APPEND, vm.CONST_STR):
            # Invert the destination for copies and old versions while keeping all bytes.
            right, wrong = (4,5) if case.law == "duplicates" else (2,3)
            packet = (*packet[:2], {right:wrong, wrong:right}.get(packet[2],packet[2]))
        programs.append(packet)
    return programs


class Snapshot:
    def __init__(self, rows):
        self.rows = rows

    def snapshot(self):
        return self.rows


def run():
    counts = Counter()
    details = []
    for case in cases("test"):
        wrong = build(case)
        checked(wrong,substitution(case))
        scored = verify(case,wrong)
        if scored["success"] or not scored["preservation"] or scored["events"] != 2:
            raise AssertionError((case.key, scored))
        counts["wrong_operand_rejected"] += 1
        counts["wrong_operand_files_detected"] += scored["initial_state"]["files_expected"] - scored["initial_state"]["paths_correct"]
        details.append(dict(id=case.key, law=case.law, files=scored["initial_state"]["files_expected"],
                            wrong_paths=scored["initial_state"]["differing_paths"]))

        # Construct the correct initial state, then replace only the event code
        # with an inert handler. Initial-state-only checks necessarily pass.
        inert = build(case)
        checked(inert,teacher(case))
        checked(inert,block(17,vm.VOID,[(vm.ARG,), (vm.DROP,)])+[(vm.ACTIVATE,17,1)])
        future = verify(case,inert)
        if not future["initial"] or future["success"] or future["events"] != 2 or not future["preservation"]:
            raise AssertionError((case.key, future))
        counts["inert_future_rejected"] += 1

        # Scoring attacks are limited to a copy of the administrative snapshot.
        def rows():
            return inert.snapshot()
        for field in ("metadata", "payload", "extraneous_empty_directory", "one_path"):
            state = rows()
            f = next(n for n in state if n["kind"] == "file")
            if field == "metadata":
                f["version"] += 1
            if field == "payload":
                f["content"] = f["content"] + b"\0"
            if field == "extraneous_empty_directory":
                state.append({"kind":"dir", "path":"/unexpected-unoccupied"})
            if field == "one_path":
                f["path"] = "/wrong/" + f["name"]
            check = audit_state(case, Snapshot(state))
            if check["success"]:
                raise AssertionError((case.key,field))
            counts[field + "_rejected"] += 1
    return dict(cases=len(details), counts=dict(sorted(counts.items())),
                affected_laws=dict(Counter(row["law"] for row in details)),
                sample_failures=details[::9])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out",type=Path)
    args = parser.parse_args()
    output = json.dumps(run(),sort_keys=True,indent=2)+"\n"
    if args.out:
        args.out.write_text(output)
    print(output,end="")
