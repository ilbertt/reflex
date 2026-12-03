"""Fit a small numerical edit output projection on a frozen pretrained causal transformer."""
import argparse
import json
from pathlib import Path
import shutil
import numpy as np
from safetensors.numpy import save_file,load_file
from .reference import Decoder
from .source import restore

ROLES=("preferred job class","minimum batch age","maximum waiting age")
NODES=(2,8,11)
VALUES=(1,2,3,7,17,29,41,73,91)
TRAIN=("Change the {} to {}","Set {} to {}","I want {} set to {}","Please update the {} to {}",
       "Use {} equal to {}","Make the {} be {}")
HELD=("For {}, my new choice is {}","From now on use {} as the {}","Let {} be the new {}")
HERE=Path(__file__).parent


def cases(split):
    rows=[]
    for role,field in enumerate(ROLES):
        for j in range(3):
            idx=role*3+j
            val=("interactive","image","indexing")[j] if role==0 else f"{VALUES[idx]} ms"
            phrases=TRAIN if split=="train" else HELD if split=="novel" else ("Now set {} to {}",)
            for i,form in enumerate(phrases):
                prompt=form.format(val,field) if split=="novel" and i in (1,2) else form.format(field,val)
                rows.append(dict(prompt=prompt,node=NODES[role],value=VALUES[idx],role=role,idx=idx))
    return rows


def fit(ref):
    rows=cases("train")
    x=np.array([np.r_[ref.forward(r["prompt"])[1],np.float32(1)] for r in rows],dtype=np.float64)
    y=np.zeros((len(rows),12))
    for k,r in enumerate(rows):
        y[k,r["role"]]=1
        y[k,3+r["idx"]]=1
    return np.linalg.solve(x.T@x + np.eye(65)*.01,x.T@y).astype("<f4")


def assess(ref,head):
    data={}
    for split in ("train","matched","novel"):
        panel=[]
        for r in cases(split):
            ids,hidden,logits=ref.forward(r["prompt"])
            scores=np.r_[hidden,np.float32(1)]@head
            op=[9,NODES[int(scores[:3].argmax())],VALUES[int(scores[3:].argmax())]]
            panel.append(dict(**r,ids=ids,neural_edit=op,exact=op[1:]==[r["node"],r["value"]],
                              vocabulary_top_id=int(logits.argmax())))
        data[split]=panel
    return data


def export(source,output,evidence,refit):
    restore(source)
    model=Decoder(source)
    output.mkdir(parents=True,exist_ok=True)
    evidence.mkdir(parents=True,exist_ok=True)
    stored=evidence/"head.safetensors"
    if refit or not stored.exists():
        head=fit(model)
        if stored.exists():
            np.testing.assert_array_equal(head,load_file(str(stored))["head"])
        else:
            save_file({"head":head},str(stored))
    else:
        head=load_file(str(stored))["head"]
    data=assess(model,head)
    records=evidence/"transformer.json"
    if records.exists(): assert json.loads(records.read_text())==data
    else: records.write_text(json.dumps(data,sort_keys=True,indent=2)+"\n")
    for f in ("trans.c","trans.h"):
        shutil.copyfile(HERE/f,output/f)
    # Layout is derived exclusively from the vocabulary and model tensors.
    tk=model.tokenizer
    pairs=sorted((a*512+b,v) for (a,b),v in tk.merge.items())
    print("BPE merges",len(pairs))
    chars=[tk.ids.get(bytes([i]),i+3) for i in range(128)]
    with (output/"trans_tables.h").open("w") as f:
        def array(name,typ,vals):
            f.write("static const "+typ+" "+name+"[]={"+",".join(map(str,vals))+"};\n")
        array("char_ids","int",chars)
        array("merge_key","int",[k for k,v in pairs])
        array("merge_id","int",[v for k,v in pairs])
        array("piece_score","float",tk.scores)
    (output/"trans_head.bin").write_bytes(head.tobytes())
    shutil.copyfile(source/"stories260K.bin",output/"stories260K.bin")
    for name,path in (("trans_weights","stories260K.bin"),("trans_head","trans_head.bin")):
        dest=output/"trans_data.S"
        with dest.open("w" if name=="trans_weights" else "a") as f:
            f.write(f'.section .weights.transformer,"a",@progbits\n.balign 16\n.global {name}\n{name}:\n.incbin "{path}"\n')
    print({k:sum(r["exact"] for r in v) for k,v in data.items()})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--evidence",type=Path,required=True)
    p.add_argument("--refit",action="store_true")
    a=p.parse_args()
    export(a.source,a.out,a.evidence,a.refit)
