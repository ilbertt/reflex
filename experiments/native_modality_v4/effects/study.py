"""Fit and evaluate the frozen, clause-factored learned effect study."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file, load_file

from .. import storage as vm
from ..controller_codec import numeric_features, request_features
from . import fixtures as fx
from .controls import installed_calls

MAX_POS = 20
VOCAB = 68
EMPTY, STOP, PAD = 2,1,0
SLOTS = 5


def encode(packet):
    return [int(i)+3 for i in packet]+[EMPTY]*(3-len(packet))


def decode(fields):
    if fields[0]==STOP:
        return None
    packet = []
    for n in fields:
        if n==EMPTY:
            break
        if n<3:
            return ()
        packet.append(n-3)
    return tuple(packet)


def observe(receipt):
    table = np.zeros((SLOTS,48),dtype=np.float32)
    cursor = 2
    for _ in range(receipt[1]):
        slot, revision, inp, out, length, size = receipt[cursor:cursor+6]
        cursor += 6
        body = receipt[cursor:cursor+size]
        if 1<=slot<=SLOTS:
            table[slot-1] = numeric_features((revision,inp,out,length,*body),48)
        cursor += size
    assert cursor==len(receipt)
    return table


def clauses(prompt):
    # The published task grammar supplies this boundary; no semantic decisions
    # or word-to-operator rules occur here.
    return prompt.split("; then ")


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.language = nn.Linear(1024,64)
        self.position = nn.Embedding(MAX_POS,64)
        self.placement = nn.Linear(2,64)
        self.hidden = nn.Sequential(nn.Linear(64,128),nn.GELU(),nn.Linear(128,64),nn.GELU())
        self.fields = nn.Linear(64,3*VOCAB)
        self.key = nn.Sequential(nn.Linear(48,64,bias=False),nn.Tanh(),nn.Linear(64,32,bias=False))
        self.query = nn.Linear(64,32)

    def forward(self,language,role,table):
        context = self.language(language) + self.placement(role)
        combined = context[:,None,:]+self.position.weight[None,:,:]
        state = self.hidden(combined)
        fields = self.fields(state).reshape(-1,MAX_POS,3,VOCAB)
        similarity = torch.einsum("btq,bsq->bts",self.query(state),self.key(table))
        similarity = similarity.masked_fill(~table.any(-1)[:,None,:],-1.e4)
        return fields,similarity


def dataset(memory):
    words, roles, tables, targets = [],[],[],[]
    panel = fx.training()
    for t in panel:
        session = fx.device(t,fx.reference_bank() if memory else {})
        table = np.zeros((5,48),dtype=np.float32)
        parts = clauses(t.prompt)
        for i,(piece,program) in enumerate(zip(parts,fx.teacher(t,memory),strict=True)):
            labels = [encode(p) for p in program]+[[STOP,EMPTY,EMPTY]]
            assert len(labels)<=MAX_POS
            for packet in program:
                result = session.step(packet)
                if result[0]:
                    raise RuntimeError((t.id,packet,result))
                if packet==(vm.OBJECTS,):
                    table = observe(result)
            words.append(request_features(piece))
            roles.append([i==0,i==len(parts)-1])
            tables.append(table.copy())
            targets.append(labels+[[PAD]*3]*(MAX_POS-len(labels)))
        assert fx.verify(t,session)["success"]
    return (np.asarray(words),np.asarray(roles,np.float32),np.asarray(tables),np.asarray(targets,np.int64))


def sync(device):
    if device.type=="cuda":
        torch.cuda.synchronize(device)


def train(memory,seed,device,root,data):
    torch.manual_seed(seed)
    if device.type=="cuda":
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats(device)
    model = Decoder().to(device)
    opt = torch.optim.AdamW(model.parameters(),lr=.003)
    arrays = [torch.as_tensor(a,device=device) for a in data]
    rng = np.random.default_rng(seed)
    history = []
    targets = 0
    sync(device)
    start = time.perf_counter()
    for step in range(1,451):
        ids = rng.integers(len(arrays[0]),size=24)
        words,roles,tables,gold = [x[ids] for x in arrays]
        logits,slots = model(words,roles,tables)
        y = gold[:,:,2].clone()
        pointer = (gold[:,:,0]==vm.APPEND+3)&(gold[:,:,1]==vm.CALL+3)
        if memory:
            y[pointer] = PAD
        losses = [F.cross_entropy(logits[:,:,j].reshape(-1,VOCAB),g.flatten(),ignore_index=PAD)
                  for j,g in enumerate((gold[:,:,0],gold[:,:,1],y))]
        loss = sum(losses)/3
        if memory:
            labels = torch.where(pointer,gold[:,:,2]-4,-100)
            # All memory training clauses contain one CALL. Its position and
            # target come only from the offline teacher on the training split.
            loss += F.cross_entropy(slots.reshape(-1,SLOTS),labels.flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        targets += int((data[3][ids,:,0]!=0).sum())
        if step in (1,150,300,450):
            history.append([step,float(loss.detach())])
    sync(device)
    seconds = time.perf_counter()-start
    path = root/("memory.safetensors" if memory else "inline.safetensors")
    save_file({k:v.detach().cpu().contiguous() for k,v in model.state_dict().items()},str(path))
    return model.eval(),dict(seed=seed,steps=450,batch_clauses=24,targets=targets,seconds=seconds,
                             targets_per_second=targets/seconds,history=history,
                             peak_bytes=torch.cuda.max_memory_allocated(device) if device.type=="cuda" else None,
                             sha256=hashlib.sha256(path.read_bytes()).hexdigest())


@torch.inference_mode()
def emit(model,prompt,session,memory,oracle=()):
    device = next(model.parameters()).device
    bank = np.zeros((5,48),dtype=np.float32)
    record = dict(packets=[],receipts=[],calls=[],corrections=[],passes=0,stops=0)
    sync(device)
    before = time.perf_counter()
    parts = clauses(prompt)
    for i,clause in enumerate(parts):
        text = torch.as_tensor(request_features(clause)[None],device=device)
        role = torch.tensor([[i==0,i==len(parts)-1]],dtype=torch.float32,device=device)
        def predict():
            fields,scores = model(text,role,torch.from_numpy(bank).to(device)[None])
            record["passes"]+=1
            return fields[0].argmax(-1).cpu().tolist(), scores[0].argmax(-1).cpu().tolist()
        ids,pointers = predict()
        for j in range(MAX_POS):
            packet = decode(ids[j])
            if packet is None:
                record["stops"]+=1
                break
            if packet[:2]==(vm.APPEND,vm.CALL) and memory:
                # The pointer head supplies the complete operand, including when
                # the ordinary third-field head abstains. Missing objects reject.
                slot = pointers[j]+1
                packet = (vm.APPEND,vm.CALL,slot)
                record["calls"].append([i,slot])
                if i<len(oracle):
                    record["corrections"].append([i,slot,oracle[i]])
                    packet = (vm.APPEND,vm.CALL,oracle[i])
            reply = session.step(packet)
            record["packets"].append(list(packet))
            record["receipts"].append(list(reply))
            if packet==(vm.OBJECTS,) and reply[0]==vm.OK:
                bank = observe(reply)
                ids,pointers = predict()
    sync(device)
    record["seconds"] = time.perf_counter()-before
    record["completed"] = record["stops"]==len(parts)
    record["image_sha256"] = hashlib.sha256(session.dump()).hexdigest()
    return record


def learned_bank(inline):
    library, checks = {},[]
    for k,t in enumerate(fx.helper_trials()):
        env = fx.device(t,{})
        record = emit(inline,t.prompt,env,False)
        outcome = fx.verify(t,env)
        packets = list(map(tuple,record["packets"]))
        structural = (len(packets)>=4 and packets[0]==(vm.BEGIN,vm.FILE,vm.VOID)
                      and packets[-2:]==[(vm.SAVE,16,0),(vm.ACTIVATE,16,1)]
                      and all(p[0]==vm.APPEND and len(p)>1 and p[1] not in (vm.CALL,vm.ANY,vm.EACH_FILE)
                              for p in packets[1:-2]))
        accepted = outcome["success"] and structural and record["completed"] and all(r[0]==0 for r in record["receipts"])
        if accepted:
            library[k] = packets[:-1]
        checks.append(dict(helper=k,trial=t.id,prompt=t.prompt,accepted=accepted,generation=record,verification=outcome))
    return library, checks


def evaluate(model,memory,mode,library):
    rows = []
    for t in fx.evaluation():
        env = fx.device(t,library if memory else {})
        expected = [fx.slots(t)[k] for k in t.effects]
        record = emit(model,t.prompt,env,memory,expected if mode=="oracle" else ())
        exact_selection = record["calls"]==[[i,s] for i,s in enumerate(expected)]
        if mode=="oracle":
            applied = [c[2] for c in record["corrections"]]
            exact_selection = applied==expected and len(record["calls"])==2
        score = fx.verify(t,env)
        stored = installed_calls(env) if memory else None
        composed = score["success"] and record["completed"] and (not memory or (exact_selection and stored==expected and all(k in library for k in t.effects)))
        rows.append(dict(id=t.id,seed=t.seed,prompt=t.prompt,effects=t.effects,cohort=t.cohort,
                         expected_slots=expected,stored_calls=stored,selection_exact=exact_selection,composed=composed,
                         generation=record,verification=score))
    return rows


def replay(blob):
    checks = blob["helpers"]
    library = {}
    for k,(t,rec) in enumerate(zip(fx.helper_trials(),checks,strict=True)):
        env = fx.device(t,{})
        generation = rec["generation"]
        assert [list(env.step(p)) for p in generation["packets"]]==generation["receipts"]
        assert fx.verify(t,env)==rec["verification"]
        if rec["accepted"]:
            library[k] = generation["packets"][:-1]
    for mode,rows in blob["conditions"].items():
        for t,r in zip(fx.evaluation(),rows,strict=True):
            assert (r["id"],r["seed"],r["prompt"])==(t.id,t.seed,t.prompt)
            env = fx.device(t,{} if mode=="inline" else library)
            g = r["generation"]
            assert [list(env.step(p)) for p in g["packets"]]==g["receipts"]
            assert hashlib.sha256(env.dump()).hexdigest()==g["image_sha256"]
            assert fx.verify(t,env)==r["verification"]


def run(root,seed,device,data):
    root.mkdir(exist_ok=True,parents=True)
    inline,first = train(False,seed,device,root,data[False])
    memory,second = train(True,seed,device,root,data[True])
    bank,helpers = learned_bank(inline)
    trials = {key:evaluate(inline if key=="inline" else memory,key!="inline",key,bank)
              for key in ("inline","memory","oracle")}
    archive = dict(seed=seed,helpers=helpers,training=[first,second],conditions=trials)
    replay(archive)
    with (root/"records.json.gz").open("wb") as file, gzip.GzipFile(filename="",fileobj=file,mode="wb",mtime=0) as compressed:
        compressed.write(json.dumps(archive,separators=(",",":"),allow_nan=False).encode())
    summary = dict(seed=seed,helpers=sorted(bank),training=[first,second],results={})
    for key,rows in trials.items():
        summary["results"][key] = dict(passed=sum(r["composed"] for r in rows),n=len(rows),
            behavioral_passed=sum(r["verification"]["success"] for r in rows),
            selection_exact=sum(r["selection_exact"] for r in rows) if key!="inline" else None,
            cells={f"{law}:{cohort}":sum(r["composed"] for r in rows if r["cohort"]==cohort and r["effects"][0]==law)
                   for law in (1,2) for cohort in ("recombined","independent")},
            passes=sum(r["generation"]["passes"] for r in rows),packets=sum(len(r["generation"]["packets"]) for r in rows),
            seconds=sum(r["generation"]["seconds"] for r in rows))
    (root/"summary.json").write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n")
    print(seed,sorted(bank),[(k,v["passed"]) for k,v in summary["results"].items()],flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--seeds",type=int,nargs="+",default=[42,91,137])
    parser.add_argument("--device",default="cuda")
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.replay:
        for seed in args.seeds:
            with gzip.open(args.out/str(seed)/"records.json.gz","rt") as source:
                replay(json.load(source))
            print("replayed",seed,flush=True)
        return
    sets = {m:dataset(m) for m in (False,True)}
    for seed in args.seeds:
        run(args.out/str(seed),seed,torch.device(args.device),sets)


if __name__=="__main__":
    main()
