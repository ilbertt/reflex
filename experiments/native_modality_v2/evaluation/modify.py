"""Score the fixed state-edit adapter on held-out field/value pairs in a transactional kernel."""
import argparse
from collections import Counter
import json
from pathlib import Path
import tempfile

from run import V1, V2, numeric_guard, read_rows, sha, wilson


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus",type=Path,default=V2/"data/modifications.jsonl")
    p.add_argument("--backbone",help="required for fresh generation")
    p.add_argument("--adapter",type=Path,default=V1/"adapters/edit.safetensors")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out",type=Path,help="new output file for fresh generations")
    mode.add_argument("--replay",type=Path,help="verify saved edits without inference")
    a = p.parse_args()
    from edit_control import Fixture, trial
    corpus = read_rows(a.corpus)
    if not corpus or any(r["split"]!="test" for r in corpus):
        p.error("the modification benchmark requires independent test rows")
    if a.out:
        if not a.backbone or a.out.exists() or a.out.with_suffix(".summary.json").exists():
            p.error("fresh generation requires a backbone and fresh output paths")
        from modeling import load_for_inference
        engine = load_for_inference(a.backbone,a.adapter,"native")
        with numeric_guard(engine):
            generations = engine.generate([r["prompt"] for r in corpus],24,constrained=False)
    else:
        generations = [json.loads(line) for line in a.replay.read_text().splitlines() if line.strip()]
        if [r["id"] for r in generations] != [r["id"] for r in corpus]:
            raise ValueError("the saved edit cohort differs from the corpus")
    records=[]
    with tempfile.TemporaryDirectory() as work:
        session = Fixture(Path(work)/"edit.sqlite")
        for row,g in zip(corpus,generations,strict=True):
            result = trial(session,row,g["ids"],g["stop_reason"])
            if a.replay and any(result[k]!=g[k] for k in ("functional_pass","exact_words","ok","applied")):
                raise ValueError("edit replay differs on "+row["id"])
            records.append({k:row[k] for k in ("id","prompt","request","target","split")} | g | result)
    passed = sum(r["functional_pass"] for r in records)
    by_field = Counter(r["target"]["offset"] for r in records if r["functional_pass"])
    report = dict(passed=passed,n=len(records),wilson_95=wilson(passed,len(records)),
                  successes_by_offset=by_field,corpus_sha256=sha(a.corpus.read_bytes()))
    if a.out:
        a.out.parent.mkdir(parents=True,exist_ok=True)
        with a.out.open("x") as handle:
            for record in records:
                handle.write(json.dumps(record,separators=(",",":"))+"\n")
        report["adapter_sha256"]=sha(a.adapter.read_bytes())
        a.out.with_suffix(".summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report))


if __name__=="__main__":
    main()
