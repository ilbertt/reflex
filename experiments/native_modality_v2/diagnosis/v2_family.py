"""Post-selection comparison of greedy numerical outputs on the two unseen families."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from fields import field, first_difference

V2 = Path(__file__).resolve().parents[1]
MODELS = ("direct-42-1000", "direct-91-1000", "progressive-42-1000")


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def opcodes(words):
    return tuple(word for word in words if 1 <= word <= 44)


def summarize(trials):
    return dict(tasks=len(trials), linked=sum(t["linked"] for t in trials),
                behavior_passed=sum(t["behavior_passed"] for t in trials),
                functional_passed=sum(t["functional_passed"] for t in trials),
                outcomes=Counter(t["outcome"] for t in trials),
                first_reference_field=Counter(t["first_reference_field"] for t in trials),
                first_transition=Counter(t["first_reference_field"]+"->"+t["first_emitted_field"] for t in trials),
                first_indexes=Counter(t["first_index"] for t in trials),
                training_opcode_sequence=sum(bool(t["training_skeleton_families"]) for t in trials),
                training_machine_image=sum(bool(t["training_image_ids"]) for t in trials),
                reference_opcode_sequence=sum(t["reference_opcode_sequence"] for t in trials))


def analyze():
    corpus = rows(V2/"data/verified.jsonl")
    training = [r for r in corpus if r["split"]=="train"]
    heldout = {r["id"]:r for r in corpus if r["split"]=="held_out_family"}
    skeletons = defaultdict(set)
    images = defaultdict(list)
    for row in training:
        image = hashlib.sha256(bytes.fromhex(row["code_hex"])).hexdigest()
        if image != row["code_sha256"]:
            raise ValueError(f"training image digest differs on {row['id']}")
        images[image].append(row["id"])
        skeletons[opcodes(row["native"])].add(row["family"])
    result = dict(training_programs=len(training), unique_training_opcode_sequences=len(skeletons), models={})
    for model in MODELS:
        trials = []
        events = rows(V2/f"results/final/{model}.jsonl")
        for event in events:
            if event["split"]!="held_out_family" or event["trial"]!=0:
                continue
            row = heldout[event["id"]]
            if row["family"]!=event["family"] or event["arm"]!="native":
                raise ValueError("unexpected task or arm")
            gold, emitted = row["native"], event["ids"]
            i = first_difference(gold, emitted)
            seq = opcodes(emitted)
            outcome = event["category"]
            if outcome=="execution_failure":
                outcome = "wrong_behavior" if event["error"]=="state, pixels or frame status differs" else "runtime_failure"
            trials.append(dict(id=event["id"],family=event["family"],linked=event["encoded"],
                               behavior_passed=event.get("behavior_pass",False),functional_passed=event["functional_pass"],
                               outcome=outcome,first_index=i,first_reference_field=field(gold,i) if i is not None else "exact",
                               first_emitted_field=field(emitted,i) if i is not None else "exact",
                               expected_id=gold[i] if i is not None and i<len(gold) else None,
                               emitted_id=emitted[i] if i is not None and i<len(emitted) else None,
                               training_skeleton_families=sorted(skeletons.get(seq,[])),
                               training_image_ids=sorted(images.get(event.get("code_sha256"),[])),
                               reference_opcode_sequence=seq==opcodes(gold)))
        if len(trials)!=len(heldout) or {t["id"] for t in trials}!=set(heldout):
            raise ValueError(f"{model}: held-out family panel is incomplete or duplicated")
        result["models"][model] = dict(by_family={
            family:summarize([t for t in trials if t["family"]==family])
            for family in sorted({t["family"] for t in trials})},trials=trials)
    return result


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path(__file__).parent/"results/v2-family.json")
    p.add_argument("--check",action="store_true")
    a = p.parse_args()
    content = json.dumps(analyze(),indent=2,sort_keys=True)+"\n"
    if a.check:
        if a.out.read_text()!=content:
            raise SystemExit("family diagnosis differs from archived evidence")
    else:
        a.out.write_text(content)
