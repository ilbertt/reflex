"""Generate verified train-only action sequences and compact the candidate tables."""
from dataclasses import dataclass
import numpy as np
import torch

from . import suite
from .device import World
from .event_abi import A, STALE
from .model_codec import (PAD, STOP, EMPTY, WIDTH, MAX_PACKETS, MAX_PASSES,
                          Observed, Assembly, MEMORY, FEEDBACK, encode, plan, request_features)


class Tables:
    def __init__(self):
        self.items=[]; self.keys={}
    def intern(self,array):
        k=array.tobytes()
        idx=self.keys.get(k)
        if idx is None:
            idx=len(self.items);self.items.append(array.copy());self.keys[k]=idx
        return idx


@dataclass
class Trace:
    prompt: str
    steps: list
    final: tuple
    goals: list


def collect(prompt,world,packets,arm,fault,banks,nodes):
    obs=Observed(arm); steps=[]
    def state():
        return (obs.response.copy(),banks.intern(obs.bank),nodes.intern(obs.nodes))
    def attempt(wanted, actual, status=0):
        wanted=tuple(map(int,wanted));actual=tuple(map(int,actual))
        prev=state()
        rc=world.step(actual)
        if rc[0]!=status:raise ValueError((prompt,wanted,actual,rc,status))
        steps.append((wanted,actual,prev))
        obs.update(actual,rc)
    if arm in FEEDBACK:attempt((A.STATUS,),(A.STATUS,))
    prefix=[]
    for p in packets:
        if p[0]==A.TX_BEGIN:prefix=[]
        if fault and p[0]==A.SAVE:
            attempt(p,(*p[:-1],p[-1]+1),STALE)
            # A refusal poisons the entire transaction. Discard its draft and
            # reconstruct every earlier operation before committing the retry.
            attempt((A.TX_ABORT,),(A.TX_ABORT,))
            for earlier in prefix:attempt(earlier,earlier)
            fault=False
        attempt(p,p);prefix.append(p)
    return Trace(prompt,steps,state(),plan(packets))


def sequences(arm,coverage="full"):
    banks,nodes=Tables(),Tables()
    cases=suite.cases("train") if coverage=="full" else suite.coverage_cases()
    traces=[];mem=arm in MEMORY
    library=suite.reference_library() if mem else None
    for case in cases:
        for corrupt in (False,True):
            world=suite.setup(case,library)
            packets=suite.teacher(case,"memory" if mem else "inline",world=world)
            row=collect(case.prompt,world,packets,arm,corrupt and arm in FEEDBACK,banks,nodes)
            if not suite.verify(case,world)["success"]:raise AssertionError(case.key)
            traces.append(row)
    for _,prompt,packets in suite.helpers():
        row=collect(prompt,World({}),packets,arm,False,banks,nodes)
        traces.extend([row]*8)
    return traces,banks,nodes


class Batches:
    def __init__(self,traces,banks,nodes,lexical,device):
        encoded=[]
        for row in traces:
            prev=[(PAD,)*WIDTH]; target=[]; states=[]
            for gold,executed,state in row.steps:
                if lexical:
                    actual,g=Assembly.line(executed),Assembly.line(gold)
                    assert len(actual)==len(g)
                    target.extend((n,)+(EMPTY,)*(WIDTH-1) for n in g)
                    prev.extend((n,)+(EMPTY,)*(WIDTH-1) for n in actual)
                    states.extend([state]*len(g))
                else:
                    target.append(encode(gold));prev.append(encode(executed));states.append(state)
            states.append(row.final);target.append((STOP,)+(EMPTY,)*(WIDTH-1))
            if len(target)>(MAX_PASSES if lexical else MAX_PACKETS):
                raise ValueError(f"reference exceeds decoder cap {len(target)}")
            encoded.append((prev,target,states))
        self.lengths=np.array([len(row[0]) for row in encoded])
        n=len(traces);length=self.lengths.max()
        prev=np.zeros((n,length,WIDTH),np.int16)
        target=np.zeros_like(prev)
        feedback=np.zeros((n,length,len(traces[0].final[0])),np.float32)
        bank_ids=np.zeros((n,length),np.int32)
        node_ids=np.zeros_like(bank_ids)
        for i,(before,after,states) in enumerate(encoded):
            m=len(before);prev[i,:m]=before;target[i,:m]=after
            for j,(receipt,obj,nod) in enumerate(states):
                feedback[i,j]=receipt;bank_ids[i,j]=obj;node_ids[i,j]=nod
        self.features=torch.tensor(np.stack([request_features(r.prompt) for r in traces]),device=device)
        self.goals=torch.tensor([r.goals for r in traces],device=device)
        self.data=[torch.from_numpy(a).to(device) for a in (prev,feedback,bank_ids,node_ids,target)]
        self.banks=torch.tensor(np.stack(banks.items),device=device)
        self.nodes=torch.tensor(np.stack(nodes.items),device=device)

    def get(self,indices,arm,lexical):
        from .model_codec import TYPED
        length=int(self.lengths[indices].max())
        idx=torch.as_tensor(indices,device=self.features.device)
        prev,feedback,bank,nod,target=(a[idx,:length] for a in self.data)
        bank=self.banks[bank.long()] if arm in MEMORY and not lexical else None
        nod=self.nodes[nod.long()] if arm in TYPED and not lexical else None
        return (self.features[idx],prev.long(),feedback,bank,nod,target.long(),self.goals[idx])
