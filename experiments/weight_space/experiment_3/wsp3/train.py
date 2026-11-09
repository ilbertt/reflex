"""Combined original/new sequence training, DAgger, and preservation losses."""
from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as TF

from wsp2.data import load_split as load2

from .extended import (ExtendedSandbox, FIELD_OPS, F, Scenario3, copy_buf,
                       copy_fd, copy_len, encode9, load_scenarios, load_split,
                       observe, reference, set_nr)
from .policy import Policy3, extended_from_base, save_policy


def seqs2(root,split):
    d=load2(Path(root)/"results/data",split);out=[]
    for i in range(int(d["scenario_index"].max())+1):
        idx=np.flatnonzero(d["scenario_index"]==i);x=np.zeros((len(idx),70),dtype=np.float32);x[:,:60]=d["x"][idx]
        out.append((x,d["y"][idx],True))
    return out


def seqs3(root,split,limit=0):
    d=load_split(root,split);n=limit or int(d["scenario_index"].max())+1
    return [(d["x"][np.flatnonzero(d["scenario_index"]==i)],d["y"][np.flatnonzero(d["scenario_index"]==i)],False) for i in range(n)]


def make_batch(seqs,ids,device):
    t=max(len(seqs[i][0]) for i in ids);x=np.zeros((len(ids),t,70),np.float32);y=np.zeros((len(ids),t,5),np.int64)
    mask=np.zeros((len(ids),t),bool);old=np.zeros((len(ids),t),bool)
    for row,i in enumerate(ids):
        a,b,c=seqs[i];n=len(a);x[row,:n]=a;y[row,:n]=b;mask[row,:n]=True;old[row,:n]=c
    return tuple(torch.from_numpy(z).to(device) for z in (x,y,mask,old))


def bit_targets(y):
    powers=torch.asarray([1<<i for i in range(12)],device=y.device)
    return ((y[...,4]&4095)[...,None]//powers)%2


def loss_for(model,out,y,mask,old,base_out,combined):
    losses=[TF.cross_entropy(out[j].reshape(-1,out[j].shape[-1]),y[...,j].reshape(-1),reduction="none").reshape(y.shape[:2]) for j in range(4)]
    losses.append(TF.binary_cross_entropy_with_logits(out[4],bit_targets(y).float(),reduction="none").mean(-1))
    ce_mask=(mask & ~old) if combined else mask
    # In the combined objective, solved original states use distillation only;
    # acquisition CE is applied to new and DAgger states.
    ce=(torch.stack(losses)*ce_mask).sum()/ce_mask.sum()/5 if ce_mask.any() else out[0].sum()*0
    if not combined or not old.any():return ce
    dist=0
    for j in range(4):
        dist=dist+TF.kl_div(TF.log_softmax(out[j],-1),TF.softmax(base_out[j],-1),reduction="none").sum(-1)
    dist=dist+((out[4]-base_out[4])**2).mean(-1)
    return ce+(dist*old).sum()/old.sum()/5


@torch.no_grad()
def accuracy(model,seqs,device):
    model.eval();correct=total=0
    for start in range(0,len(seqs),32):
        ids=list(range(start,min(start+32,len(seqs))));x,y,mask,_=make_batch(seqs,ids,device);out,_=model(x)
        ok=out[0].argmax(-1)==y[...,0]
        for j in range(3):ok&=out[j+1].argmax(-1)==y[...,j+1]
        ok&=((out[4]>0)==bit_targets(y).bool()).all(-1)
        correct+=int((ok&mask).sum());total+=int(mask.sum())
    return correct/total


def dagger(model,seed,device,n=12):
    """Aggregate states visited by the learned policy on static expert PC programs."""
    rng=np.random.default_rng(seed);new=[]
    tables={
      "copy":[F("lw",24,21,0),F("sw",0,25,24,0),F("addi",17,0,imm=93),F("addi",10,0,0),F("ecall")],
      "bwrite":[copy_fd(),copy_buf(),copy_len(),set_nr("write"),F("ecall"),F("blt",0,10,0,-20),
                F("beq",0,10,22,16),F("add",21,21,10),F("sub",22,22,10),F("jal",0,imm=-36),
                F("addi",17,0,imm=93),F("addi",10,0,0),F("ecall")]}
    for i in range(n):
        op=("copy","bwrite")[i%2];outcomes=("eintr","partial","success") if op=="bwrite" else ()
        s=Scenario3(f"dagger-{seed}-{i}","train",(op,),i%3,0x8000+64*(i%3),0xB000,4+2*(i%4),outcomes,0x2000,600000+seed*100+i)
        env=ExtendedSandbox(s);h=model.initial(1,device);xs=[];ys=[]
        for step in range(32):
            if env.halted:break
            slot=(env.cpu.pc-s.pc_start)//4;table=tables[op]
            if slot<0 or slot>=len(table):break
            x=observe(env);f=table[slot];xs.append(x);ys.append([FIELD_OPS.index(f.op),f.rd,f.rs1,f.rs2,f.imm])
            xt=torch.from_numpy(x[None]).to(device)
            with torch.no_grad():h,out=model.step(xt,h)
            op_idx=int(out[0].argmax(-1));regs=[int(out[j].argmax(-1)) for j in range(1,4)]
            bits=(out[4][0]>0).cpu().int().tolist();imm=sum(b<<j for j,b in enumerate(bits));imm=imm-4096 if imm&2048 else imm
            pred=F(FIELD_OPS[op_idx],*regs,imm)
            try:env.execute(encode9(pred))
            except Exception:break
        if xs:new.append((np.stack(xs),np.asarray(ys,np.int64),False))
    return new


def train(mode,objective,seed,exp2,data,out,epochs=100,batch=32,lr=.001,device="mps",new_limit=0):
    torch.manual_seed(seed);np.random.seed(seed);model=Policy3(mode).to(device)
    trainable=[p for p in model.parameters() if p.requires_grad];opt=torch.optim.AdamW(trainable,lr=lr,weight_decay=1e-4)
    old=seqs2(exp2,"train");new=seqs3(data,"train",new_limit);train_seqs=old+new
    val_old=seqs2(exp2,"val");val_new=seqs3(data,"val");history=[];consumed=updates=0;t0=time.perf_counter();dagger_steps=0
    for epoch in range(epochs+1):
        if epoch%5==0 or epoch==epochs:
            history.append({"epoch":epoch,"old_word_accuracy":accuracy(model,val_old,device),"new_word_accuracy":accuracy(model,val_new,device),
                            "examples_consumed":consumed,"updates":updates,"dagger_steps":dagger_steps,
                            "last_loss":float(loss.detach().cpu()) if epoch else None,
                            "learned_weight_norm":float(model.learned.weight.norm()) if hasattr(model,"learned") else None})
            print(mode,objective,seed,epoch,history[-1],flush=True)
        if epoch==epochs:break
        if objective in ("dagger","combined") and epoch in (9,19,29,39,49,59,69,79,89):
            added=dagger(model,seed*1000+epoch,device);dagger_steps+=sum(len(z[0]) for z in added)
            # Replace prior aggregate to bound memory; all rounds are deterministic logged counts.
            train_seqs=old+new+added
        model.train();order=np.random.default_rng(seed*1000+epoch).permutation(len(train_seqs))
        for start in range(0,len(order),batch):
            ids=order[start:start+batch].tolist();x,y,mask,old_mask=make_batch(train_seqs,ids,device)
            with torch.no_grad():
                hb=model.base.initial_state(len(ids),device);base_seq=[]
                for t in range(x.shape[1]):hb,bo=model.base.step(x[:,t,:60],hb);base_seq.append(extended_from_base(bo))
                base_out=[torch.stack([s[j] for s in base_seq],1) for j in range(5)]
            logits,_=model(x);loss=loss_for(model,logits,y,mask,old_mask,base_out,objective=="combined")
            opt.zero_grad(set_to_none=True);loss.backward();opt.step();updates+=1;consumed+=int(mask.sum())
    model.eval();save_policy(model,out,mode=mode,objective=objective,seed=seed,new_limit=new_limit,epochs=epochs)
    metrics={"mode":mode,"objective":objective,"seed":seed,"device":device,"new_scenarios":len(new),"original_scenarios":len(old),
             "epochs":epochs,"updates":updates,"examples_consumed":consumed,"dagger_steps":dagger_steps,
             "runtime_seconds":time.perf_counter()-t0,"peak_rss_mb":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2,
             "parameters":sum(p.numel() for p in model.parameters()),"trainable_parameters":sum(p.numel() for p in model.parameters() if p.requires_grad)}
    Path(out).with_suffix(".train.json").write_text(json.dumps(metrics,indent=2)+"\n")
    Path(out).with_suffix(".history.json").write_text(json.dumps(history,indent=2)+"\n")


def main():
    p=argparse.ArgumentParser();p.add_argument("--mode",choices=("gru","full","output_only","residual","gated"),required=True)
    p.add_argument("--objective",choices=("ce","dagger","combined"),default="ce");p.add_argument("--seed",type=int,default=0)
    p.add_argument("--exp2",default="experiments/weight_space/experiment_2");p.add_argument("--data",default="experiments/weight_space/experiment_3/results/data")
    p.add_argument("--out",required=True);p.add_argument("--epochs",type=int,default=100);p.add_argument("--batch",type=int,default=32)
    p.add_argument("--lr",type=float,default=.001);p.add_argument("--device",default="mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--new-limit",type=int,default=0);a=p.parse_args();train(a.mode,a.objective,a.seed,a.exp2,a.data,a.out,a.epochs,a.batch,a.lr,a.device,a.new_limit)


if __name__=="__main__":main()
