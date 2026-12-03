"""Feature caching and numerical role supervision for the training program only."""
import gzip
import json
from pathlib import Path
import numpy as np
import torch
from .model import C,P,S,META,candidate_features,state_features,collapse
from .corpus import CLASS,MS,MIB,EVENTREF,INT,INSPECT,REJECT,STOP


def write_json(path, data):
    raw=json.dumps(data,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    path.write_bytes(gzip.compress(raw,mtime=0) if path.suffix==".gz" else raw+b"\n")


def load_json(path):
    raw=Path(path).read_bytes()
    return json.loads(gzip.decompress(raw) if str(path).endswith(".gz") else raw)


def target_type(action):
    if len(action)>3:return action[3]
    _,field,_=action
    return (CLASS,MS,MS,INT,EVENTREF)[field]


def matches(obj,action):
    typ=target_type(action)
    return (obj[0]==typ or action[1]==3 and obj[0] in (INT,MIB) and typ in (INT,MIB)) and obj[1]==action[2]


def training_states(rows):
    expanded=[]
    for r in rows:
        if r.get("requires_inspection"):
            expanded.append(dict(r,feedback=0,target=[[INSPECT,0,0]]))
            expanded.append(dict(r,feedback=1))
        else:
            expanded.append(dict(r,feedback=0))
    return expanded


def batch_data(rows,cache,objects,labels):
    width=max(len(cache[r["prompt"]]["ends"]) for r in rows)
    b={k:[] for k in ("raw","pre","ffn","energy","live","state","at","after","meta","available","op","field","positive","label")}
    for r in rows:
        text=r["prompt"];z=cache[text]
        n=len(z["ends"]);remain=width-n
        for key in ("raw","ffn","pre"):
            b[key].append(np.pad(z[key],((0,remain),(0,0))))
        b["energy"].append(np.pad(z["energy"],(0,remain),constant_values=1))
        b["live"].append(np.arange(width)<n)
        b["state"].append(state_features(r["prior"],r.get("feedback",0)))
        objs=objects[text]
        assert len(objs)<=C
        meta=np.zeros((C,META),np.float32);p=np.zeros(C,np.int64);q=p.copy()
        for i,(at,after,features) in enumerate(candidate_features(objs,z["ends"])):
            p[i],q[i],meta[i]=at,after,features
        b["meta"].append(meta);b["at"].append(p);b["after"].append(q);b["available"].append(np.arange(C)<len(objs))
        positives=np.zeros((2,C),bool)
        ops=np.full(2,STOP);fields=np.full(2,-100);literal=np.full(2,-100)
        for i,a in enumerate(r["target"]):
            if i>=2:raise ValueError(r["id"])
            ops[i]=a[0]
            if a[0] in (INSPECT,REJECT):continue
            fields[i]=a[1]
            literal[i]=labels.get((target_type(a),a[2]),-100)
            positives[i,:len(objs)]=[matches(o,a) for o in objs]
        b["op"].append(ops);b["field"].append(fields);b["positive"].append(positives);b["label"].append(literal)
    return {k:torch.from_numpy(np.stack(a)) for k,a in b.items()}


def emit(model,b,labels,objects):
    with torch.inference_mode():
        op,field,ptr,literal=model(b)
    decoded=[]
    for i,objs in enumerate(objects):
        actions=[]
        for j in range(2):
            kind=int(op[i,j].argmax());slot=int(field[i,j].argmax())
            if kind==STOP:break
            if kind in (INSPECT,REJECT):
                actions.append([kind,0,-1])
                break
            if model.mode=="closed":
                typ,val=labels[int(literal[i,j].argmax())]
                arg=next((k for k,o in enumerate(objs) if matches(o,[kind,slot,val,typ])),-1)
            else:arg=int(ptr[i,j].argmax())
            actions.append([kind,slot,arg])
        decoded.append(actions)
    return decoded
