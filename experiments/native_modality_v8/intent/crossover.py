"""Cross wording, introductory phrase and observed revision on fixed held laws."""
import argparse
from collections import Counter
import json
from dataclasses import asdict
from unittest.mock import patch
from pathlib import Path

from experiments.native_modality_v7.learning.corpus import Law, teacher
from experiments.native_modality_v7.learning.model import Emitter
from experiments.native_modality_v7.learning.study import unz, score
from experiments.native_modality_v7.lifecycle.device import LifecycleDevice
from .quantities import normalize
from .study import publish, SLOTS
from .corpus import REGRESSION
from experiments.native_modality_v7.learning.model import observed_numbers

AMBIGUOUS_NUMERIC = (
    "Run images first and group other jobs for 20 ms. Use a sensible upper bound.",
    "Use 30 ms of waiting time for the rest. Pick an appropriate class and triggering events.",
    "Change the maximum wait to 70 ms. I haven't decided what should run first.",
)


def run(root,v7,replay):
    panel = [r for r in unz(root/"corpus.json.gz")["test"] if r["dialect"]==4]
    winner=json.loads((root/"selection.json").read_text())["selected"]
    data={}
    summary={}
    for label,model in [("v7-normalized-42",Emitter(v7/"learning/typed-42")),(winner,Emitter(root/winner))]:
        records=[]
        exact=Counter()
        prefix="Replace the running policy. "
        for r in panel:
            assert r["prompt"].startswith(prefix)
            for prefixed in (False,True):
                for revision in (0,1):
                    prompt=normalize(r["prompt"] if prefixed else r["prompt"][len(prefix):])
                    row=dict(**r)
                    row["revision"]=revision
                    code,_=model(prompt,revision)
                    verdict=score(row,code)
                    key=f"prefix{int(prefixed)}_rev{revision}"
                    exact[key]+=verdict["exact"]
                    variants={}
                    if prefixed and revision:
                        gold=teacher(Law(**r["law"]),revision)
                        fixes={**SLOTS,"numeric":[5,8,11],"all":[2,4,5,8,11,*SLOTS["events"]]}
                        for field,positions in fixes.items():
                            modified=[list(q) for q in code]
                            for i in positions: modified[i]=gold[i]
                            variants[field]=score(row,modified)["exact"]
                            exact[f"fix_{field}"]+=variants[field]
                    records.append(dict(row=r["id"],intro=prefixed,revision=revision,prompt=prompt,packets=code,
                                        exact=verdict["exact"],first_errors=verdict["first_errors"],fixes=variants))
        ambiguous=[]
        for prompt in AMBIGUOUS_NUMERIC:
            code,meta=model(normalize(prompt),0)
            device,receipts=LifecycleDevice().transaction(code)
            ambiguous.append(dict(prompt=prompt,packets=code,accepted=device is not None,receipts=receipts,error=meta["error"]))
        # Independently change the sentence encoder input and the quantity-bank input.
        # This controlled host intervention never enters either guest executable.
        bank_cross={}
        law=Law(1,10,0,20,5000,4)
        for word_numeric in (False,True):
            for bank_numeric in (False,True):
                text=normalize(REGRESSION) if word_numeric else REGRESSION
                bank=observed_numbers(normalize(REGRESSION) if bank_numeric else REGRESSION)
                with patch("experiments.native_modality_v7.learning.model.observed_numbers",return_value=bank):
                    packets,_=model(text,0)
                outcome=score(dict(law=asdict(law),revision=0),packets)
                bank_cross[f"sentence{int(word_numeric)}_bank{int(bank_numeric)}"]=dict(
                    bank=[v for v,_ in bank],batch=packets[8][2],deadline=packets[11][2],
                    exact=outcome["exact"],event_exact=outcome["events"],packets=packets)
        data[label]=dict(rows=records,ambiguous=ambiguous,five_seconds_bank=bank_cross)
        summary[label]=dict(n=len(panel),exact=dict(sorted(exact.items())),
                            five_seconds_bank={k:{field:v[field] for field in ("batch","deadline","exact","event_exact")} for k,v in bank_cross.items()},
                            ambiguous_with_numbers_accepted=sum(r["accepted"] for r in ambiguous))
    publish(root,"crossover.json.gz",data,replay)
    publish(root,"crossover-summary.json",summary,replay)
    print(summary,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--v7",type=Path,required=True)
    p.add_argument("--replay",action="store_true")
    args=p.parse_args()
    run(args.out,args.v7,args.replay)
