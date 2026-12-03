"""Fresh standalone CPU decisions, functional replay, and a wording-only post-fit intervention."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import torch
from safetensors.torch import load_file
from . import relational as r

def restore(path):
    model=r.Predictor()
    model.load_state_dict(load_file(str(path)))
    return model.eval()

def verify(root):
    output={}
    for seed in r.SEEDS:
        folder=root/str(seed)
        with gzip.open(folder/"records.json.gz","rt") as f:header,*rec=[json.loads(line) for line in f]
        model=restore(folder/"helper.safetensors");bank={}
        for i,attr in enumerate(r.ATTRS):
            s=r.vm.Storage([]);fresh=r.emit(model,"Return a file's "+attr,s)
            assert all(fresh[k]==header["helpers"][i][k] for k in fresh)
            ref=r.vm.Storage([]);r.corpus.checked(ref,r.helpers()[i])
            ok=s.dump()==ref.dump()
            assert ok==header["helpers"][i]["ok"]
            if ok:bank[i]=fresh["packets"]
        lookup={ex.case.key:ex for split in ("control","duplicate") for ex in r.data(split)}
        counts=Counter();first={}
        for arm in ("inline","memory"):
            m=restore(folder/(arm+".safetensors"));lib=bank if arm=="memory" else {}
            for row in (v for v in rec if v["arm"]==arm):
                ex=lookup[row["id"]];s=r.world(ex,lib);fresh=r.emit(m,ex.case.prompt,s)
                assert all(row[k]==fresh[k] for k in fresh)
                assert r.judge(ex,s)==row["passed"]
                counts[arm+"_"+row["split"]]+=row["passed"]
                if row["split"]!="duplicate":continue
                s=r.world(ex,lib)
                prompt="Find files with identical bytes. If another copy has an earlier arrival, file this one in duplicates. Keep the rest in originals."
                revised=r.emit(m,prompt,s)
                counts[arm+"_decomposed_wording"]+=r.judge(ex,s)
                target=[tuple(p) for p in r.code(ex,bool(lib) if arm=="memory" else False)]
                for label,result in (("ordinary",fresh),("component_wording",revised)):
                    words=[tuple(p) for p in result["packets"]]
                    counts[arm+"_"+label+"_exact_code"]+=int(target==words)
                    i=next((j for j,(p,q) in enumerate(zip(words,target)) if p!=q),None)
                    if i is not None:first.setdefault(arm+"_"+label,dict(case=ex.case.key,position=i,actual=words[i],expected=target[i]))
        output[str(seed)]=dict(counts=dict(counts),first_disagreements=first,learned_helpers=len(bank),verified=len(rec))
    return output

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("data",type=Path);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(1);a.out.write_text(json.dumps(verify(a.data),indent=2,sort_keys=True)+"\n")
