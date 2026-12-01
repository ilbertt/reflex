"""Bounded same-prompt DPO from independently executed, train-only native samples."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import itertools
import json
from pathlib import Path
import random
import time

import torch
from torch.nn import functional as F

from feedback import read_attempts, read_train_corpus, probe
from grammar import Grammar
from modeling import Engine, Settings, _file, _pad, load_adapter, read_inference_adapter, wire
from train import save
from export_adapter import export


def sha(b):
    return hashlib.sha256(b).hexdigest()


def jsonl(path, rows):
    path.write_text("".join(json.dumps(row,separators=(",",":"))+"\n" for row in rows))


def collect(train, events, oracle_seed):
    cache, candidates, groups = {}, [], defaultdict(lambda: {True:{},False:{}})
    counts=Counter()
    for sample,evidence in events:
        ident = sample["id"]
        row = train[ident]
        if (sample["split"],sample["prompt"],sample["family"]) != ("train",row["prompt"],row["family"]):
            raise ValueError("preference attempt is not from its original training prompt")
        words = sample["ids"]
        record={"id":ident,"evidence":evidence,"logged_pass":sample["functional_pass"],
                "stop_reason":sample["stop_reason"]}
        candidates.append(record)
        if (sample["stop_reason"]!="commit" or not words or words[-1]!=wire.COMMIT
                or any(type(v) is not int or not 0<=v<wire.VOCAB_SIZE for v in words)):
            record["decision"]="incomplete_or_malformed"
        else:
            stream_sha=sha(wire.from_symbols(words))
            key=(ident,stream_sha)
            seed=int(sha(f"dpo-verification/{oracle_seed}/{ident}".encode())[:8],16)
            if key not in cache:
                cache[key]=probe(row,words,seed)
            passed,code,observation=cache[key]
            record.update(stream_sha256=stream_sha,code_sha256=sha(code) if code is not None else None,
                          verified_pass=bool(passed),verification=observation,verification_seed=seed)
            if code is None:
                record["decision"]="link_failure"
            elif bool(passed)!=sample["functional_pass"]:
                record["decision"]="verification_disagrees"
            elif stream_sha in groups[ident][bool(passed)]:
                record["decision"]="duplicate_trajectory"
            else:
                record["decision"]="eligible"
                groups[ident][bool(passed)][stream_sha]=dict(
                    ids=words,stream_sha256=stream_sha,code_sha256=sha(code),
                    logged_pass=sample["functional_pass"],verified_pass=bool(passed),evidence=evidence)
        counts[record["decision"]]+=1
    pairs=[]
    for ident,cohort in sorted(groups.items()):
        for chosen,rejected in itertools.product(cohort[True].values(),cohort[False].values()):
            if chosen["code_sha256"]==rejected["code_sha256"]:
                raise ValueError("same prompt and machine code have opposing verified outcomes")
            pair_id=sha(f"{ident}/{chosen['stream_sha256']}/{rejected['stream_sha256']}".encode())
            pairs.append({"pair_id":pair_id,"id":ident,"prompt":train[ident]["prompt"],
                          "family":train[ident]["family"],"chosen":chosen,"rejected":rejected})
    return pairs,candidates,dict(counts)


@dataclass
class Trajectory:
    inputs: list
    targets: list
    grammar_mask: torch.Tensor


def trajectory(engine,prompt,words):
    prefix=engine.prompt_ids(prompt)
    g=Grammar()
    legal=torch.zeros((len(words),engine.native.bias.numel()),dtype=torch.bool)
    for i,word in enumerate(words):
        choices=g.allowed()
        if word not in choices:
            raise ValueError("committed sampled trajectory violates native grammar")
        legal[i,choices]=True
        g.push(word)
    if not g.done:
        raise ValueError("sampled trajectory is incomplete")
    # Include the observed final COMMIT; generation did not sample an additional EOS.
    return Trajectory(prefix+[engine.vocab+w for w in words[:-1]],[-100]*(len(prefix)-1)+words,legal)


def logps(engine, trajectories):
    ids, mask = _pad([t.inputs for t in trajectories],engine.pad,engine.device)
    y,_ = _pad([t.targets for t in trajectories],-100,engine.device)
    embed,output=engine.native.weights()
    hidden=engine.lm.model(inputs_embeds=engine._embed(ids,embed),attention_mask=mask,use_cache=False).last_hidden_state
    valid=y!=-100
    logits=F.linear(hidden[valid],output,engine.native.bias.to(hidden.dtype)).float()
    legal=torch.cat([t.grammar_mask for t in trajectories]).to(engine.device)
    logits=logits.masked_fill(~legal,-torch.inf)
    values=logits.log_softmax(-1).gather(1,y[valid][:,None]).squeeze(1)
    return torch.stack([x.sum() for x in values.split([len(t.grammar_mask) for t in trajectories])])


def dpo_loss(chosen,rejected,reference_margin,beta):
    relative=(chosen-rejected)-reference_margin
    return -F.logsigmoid(beta*relative).mean(), relative


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone",required=True)
    parser.add_argument("--adapter",type=Path,required=True)
    parser.add_argument("--corpus",type=Path,required=True)
    parser.add_argument("--attempts",type=Path,nargs="+",required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--steps",type=int,default=50)
    parser.add_argument("--batch-size",type=int,default=2,help="distinct training prompts per optimizer step")
    parser.add_argument("--lr",type=float,default=5e-5)
    parser.add_argument("--beta",type=float,default=.1)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--oracle-seed",type=int,default=20261203)
    args=parser.parse_args()
    if not 1<=args.steps<=60 or min(args.batch_size,args.beta,args.lr)<=0:
        parser.error("this bounded preference pilot permits 1–60 updates and positive batch size, beta and lr")
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("use an empty output directory to preserve previous runs")
    train=read_train_corpus(args.corpus)
    events=read_attempts(args.attempts,train)
    start=time.monotonic()
    pairs,candidates,counts=collect(train,events,args.oracle_seed)
    args.out.mkdir(exist_ok=True,parents=True)
    jsonl(args.out/"candidates.jsonl",candidates)
    jsonl(args.out/"pairs.jsonl",pairs)
    summary={"method":"DPO; grammar-legal unit-temperature summed numerical logp through COMMIT; no artificial EOS",
             "recorded_attempts":len(events),"distinct_behavior_pairs":len(pairs),
             "distinct_paired_train_prompts":len({p["id"] for p in pairs}),
             "verification_counts":counts,"verification_s":time.monotonic()-start,
             "attempt_files":[{"name":p.name,"sha256":sha(p.read_bytes())} for p in args.attempts],
             "corpus_sha256":sha(args.corpus.read_bytes()),"initial_adapter_sha256":sha(_file(args.adapter).read_bytes()),
             "lr":args.lr,"beta":args.beta,"seed":args.seed,"oracle_seed":args.oracle_seed}
    if not pairs:
        summary.update(outcome="no_genuine_pairs",updates=0)
        (args.out/"preference.json").write_text(json.dumps(summary,indent=2)+"\n")
        print(json.dumps(summary),flush=True)
        return
    initial=read_inference_adapter(args.adapter)
    cfg=Settings(**initial["spec"]["settings"])
    if cfg.arm!="native":
        raise ValueError("DPO requires a native starting adapter")
    engine=Engine(args.backbone,cfg).eval()
    load_adapter(engine,initial)
    start_step=initial.get("steps")
    del initial
    summary.update(parent_steps=start_step,trainable_parameters=sum(v.numel() for v in engine.trainable().values()))
    trajectories={}
    indices=[]
    for p in pairs:
        keys=[]
        for label in ("chosen","rejected"):
            candidate=p[label]
            key=(p["id"],candidate["stream_sha256"])
            if key not in trajectories:
                trajectories[key]=trajectory(engine,p["prompt"],candidate["ids"])
            keys.append(key)
        indices.append(keys)
    # Score the initial adapter once with no optimizer updates, then detach/cache
    # every reference score on CPU. The reference cannot move with the policy.
    keys=list(trajectories)
    ref={}
    with torch.no_grad():
        for i in range(0,len(keys),2*args.batch_size):
            group=keys[i:i+2*args.batch_size]
            ref.update(zip(group,logps(engine,[trajectories[k] for k in group]).tolist(),strict=True))
    for p,(c,r) in zip(pairs,indices):
        p.update(reference_chosen_logp=ref[c],reference_rejected_logp=ref[r])
    jsonl(args.out/"pairs.jsonl",pairs)
    by_prompt=defaultdict(list)
    for i,pair in enumerate(pairs):
        by_prompt[pair["id"]].append(i)
    sampler=random.Random(args.seed)
    params=list(engine.trainable().values())
    optimizer=torch.optim.AdamW(params,lr=args.lr,weight_decay=0.)
    # Eval mode disables stochastic dropout; gradients still update all adapter parameters.
    prompt_ids=sorted(by_prompt)
    batch=min(args.batch_size,len(prompt_ids))
    history=[]
    if engine.device.type=="cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    start=time.monotonic()
    total_words=0
    for step in range(1,args.steps+1):
        chosen_indices=[sampler.choice(by_prompt[ident]) for ident in sampler.sample(prompt_ids,batch)]
        order=[k for i in chosen_indices for k in indices[i]]
        scores=logps(engine,[trajectories[k] for k in order]).view(batch,2)
        ref_margins=scores.new_tensor([ref[indices[i][0]]-ref[indices[i][1]] for i in chosen_indices])
        loss,relative=dpo_loss(scores[:,0],scores[:,1],ref_margins,args.beta)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        optimizer.step()
        n=sum(len(trajectories[k].grammar_mask) for k in order)
        total_words+=n
        record={"step":step,"loss":float(loss.detach()),"relative_margin":float(relative.detach().mean()),
                "grad_norm":float(grad),"target_tokens":n,"pair_ids":[pairs[i]["pair_id"] for i in chosen_indices],
                "elapsed_s":time.monotonic()-start}
        history.append(record)
        if step==1 or step%10==0 or step==args.steps:
            print(json.dumps(record),flush=True)
    elapsed=time.monotonic()-start
    summary.update(outcome="trained",updates=args.steps,effective_pairs_per_step=batch,training_s=elapsed,
                   pair_updates_per_s=args.steps*batch/elapsed,target_tokens_per_s=total_words/elapsed,
                   peak_cuda_bytes=torch.cuda.max_memory_allocated() if engine.device.type=="cuda" else None,
                   device=str(engine.device),gpu=torch.cuda.get_device_name() if engine.device.type=="cuda" else None)
    with torch.no_grad():
        final={}
        for i in range(0,len(keys),2*args.batch_size):
            group=keys[i:i+2*args.batch_size]
            final.update(zip(group,logps(engine,[trajectories[k] for k in group]).tolist(),strict=True))
    for p,(c,r) in zip(pairs,indices):
        p.update(final_chosen_logp=final[c],final_rejected_logp=final[r])
    summary["training_pairs_relative_margin_improved"]=sum(
        (final[c]-final[r])>(ref[c]-ref[r]) for c,r in indices)
    jsonl(args.out/"pairs.jsonl",pairs)
    (args.out/"preference.json").write_text(json.dumps(summary,indent=2)+"\n")
    save(engine,optimizer,sampler,(start_step or 0)+args.steps,history,args.out,summary)
    export(args.out,args.out/"adapter.safetensors")
    print(json.dumps(summary),flush=True)


if __name__=="__main__":
    main()
