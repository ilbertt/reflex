"""Matched v2 experiments on one backbone and one train-only sampler."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import time

from curriculum import V1, mixed_example, mixed_loss, stage_at
import torch
from modeling import Settings, Engine, load_adapter

# This entry point shares a filename with the v1 trainer. Load its checkpoint writer explicitly.
import importlib.util
spec = importlib.util.spec_from_file_location("reflex_v1_train", V1 / "train.py")
legacy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(legacy)


def run(args):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    arm = "assembly" if args.method == "assembly" else "native"
    cfg = Settings(arm, "random" if args.method.endswith("-random") else "semantic", seed=args.seed)
    engine = Engine(args.backbone, cfg).train()
    params = engine.trainable()
    groups = []
    for native, rate in ((False, 3e-4), (True, 3e-3)):
        subset = [p for name,p in params.items() if name.startswith("native.") == native]
        if subset:
            groups.append({"params":subset, "lr":rate})
    opt = torch.optim.AdamW(groups, weight_decay=.01)
    sampler = random.Random(cfg.seed)
    rows = legacy.read_rows(args.corpus)
    source_rows = len(rows)
    if args.replay:
        extras = legacy.read_rows(args.replay, replay=True)
        allowed = {(r["id"], r["prompt"], r["family"]) for r in rows}
        if any((r["id"], r["prompt"], r["family"]) not in allowed for r in extras):
            raise ValueError("unrecognized replay prompt")
        rows.extend(extras)
    transfer_rows = []
    if args.transfer:
        transfer_rows = legacy.read_rows(args.transfer, replay=True)
        identifiers = {r["id"] for r in map(json.loads,args.corpus.read_text().splitlines())}
        if any(r["id"] in identifiers for r in transfer_rows):
            raise ValueError("transfer dataset overlaps an experiment task")
        rows.extend(transfer_rows)
    digest = hashlib.sha256(args.corpus.read_bytes()).hexdigest()
    history = []
    if args.resume:
        saved = torch.load(args.resume/"adapter.pt", map_location="cpu", weights_only=True)
        if saved["metadata"]["method"] != args.method or saved["metadata"]["corpus_sha256"] != digest:
            raise ValueError("incompatible continuation")
        load_adapter(engine,saved)
        opt.load_state_dict(saved["optimizer"])
        sampler.setstate(saved["sampler"])
        history = saved["history"]
        del saved
    start = len(history)
    if start >= args.until or (args.out/"adapter.pt").exists():
        raise ValueError("choose a fresh output and a later stopping step")
    valid_rows = [r for r in map(json.loads,args.corpus.read_text().splitlines()) if r["split"]=="validation"]
    valid = [engine.training_example(r) for r in valid_rows]
    native = [engine.training_example(r) for r in rows]
    bank = {"native": native}
    def examples(stage):
        if stage not in bank:
            bank[stage] = [mixed_example(engine,r,stage) for r in rows]
        return bank[stage]
    snapshots = set(args.save_at)
    trainable = sum(p.numel() for p in params.values())
    meta = dict(method=args.method, corpus_sha256=digest, backbone=args.backbone, seed=cfg.seed,
                batch_size=4, training_rows=source_rows, replay_rows=len(rows)-source_rows-len(transfer_rows),
                transfer_rows=len(transfer_rows), transfer_sha256=legacy.file_hash(args.transfer) if args.transfer else None,
                replay_sha256=legacy.file_hash(args.replay) if args.replay else None,
                resume=str(args.resume) if args.resume else None, resume_step=start,
                trainable_parameters=trainable, gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                lr=3e-4,row_lr=3e-3,deterministic=True, validation_losses={})
    args.out.mkdir(parents=True,exist_ok=True)
    total_targets = sum(m["target_tokens"] for m in history)
    seconds = 0.
    torch.cuda.reset_peak_memory_stats()
    for step in range(start+1,args.until+1):
        stage = stage_at(step) if args.method.startswith("progressive") or args.method=="interleaved" else "native"
        pool = examples(stage)
        chosen = sampler.sample(range(len(rows)),4)
        batch = [pool[i] for i in chosen]
        if args.method=="interleaved" and stage!="native":
            # Two of the same four sampled programs use the final output channel from update one.
            for pos in (0,2):
                inputs,labels=native[chosen[pos]]
                batch[pos]=(inputs,[engine.vocab+y if y>=0 else y for y in labels])
        opt.zero_grad(set_to_none=True)
        tic = time.perf_counter()
        if stage != "native":
            loss,count = mixed_loss(engine,batch)
        else:
            loss,count = engine.loss(batch)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(list(params.values()),1.,error_if_nonfinite=True)
        opt.step()
        torch.cuda.synchronize()
        seconds += time.perf_counter()-tic
        history.append(dict(step=step, stage="assembly" if arm=="assembly" else stage,
                            loss=loss.item(), grad_norm=norm.item(), target_tokens=count,
                            padded_input_tokens=4*max(len(e[0]) for e in batch), elapsed_s=seconds))
        crossed = total_targets < args.token_snapshot <= total_targets+count
        total_targets += count
        if step % 100 == 0 or step in snapshots or crossed or step==args.until:
            print(step,history[-1]["stage"],round(loss.item(),4),total_targets,round(seconds,2),flush=True)
        if step in snapshots or crossed or step==args.until:
            with torch.no_grad():
                engine.eval()
                nll = 0.
                n = 0
                for offset in range(0,len(valid),4):
                    vloss,tokens = engine.loss(valid[offset:offset+4])
                    nll += vloss.item()*tokens
                    n += tokens
                engine.train()
            meta["validation_losses"][str(step)] = nll/n
            meta.update(training_s=seconds, target_tokens_total=total_targets,
                        peak_cuda_bytes=torch.cuda.max_memory_allocated(),
                        target_tokens_per_s=sum(m["target_tokens"] for m in history[start:])/seconds)
            if crossed:
                legacy.save(engine,opt,sampler,step,history,args.out/"token-match",meta)
            if step in snapshots and step != args.until:
                legacy.save(engine,opt,sampler,step,history,args.out/f"step-{step}",meta)
    legacy.save(engine,opt,sampler,args.until,history,args.out,meta)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method",choices=("assembly","direct","progressive","progressive-random","direct-random","interleaved"),required=True)
    p.add_argument("--backbone",default="/tmp/reflex-v1/qwen")
    p.add_argument("--corpus",type=Path,default=Path(__file__).parent/"data/verified.jsonl")
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--until",type=int,required=True)
    p.add_argument("--save-at",type=int,nargs="*",default=[])
    p.add_argument("--token-snapshot",type=int,default=0)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--resume",type=Path)
    p.add_argument("--replay",type=Path)
    p.add_argument("--transfer",type=Path)
    run(p.parse_args())
