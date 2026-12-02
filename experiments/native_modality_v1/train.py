"""Matched response-only supervised adaptation. Only split=train rows may update weights."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import time

import torch

from modeling import Settings, Engine, load_adapter, _file


def read_rows(path, *, replay=False):
    rows = []
    with Path(path).open() as source:
        for i,line in enumerate(source,1):
            if not line.strip():
                continue
            row = json.loads(line)
            if row["split"] != "train":
                if replay:
                    raise ValueError(f"{path}:{i}: replay may only contain train examples")
                continue
            for key in ("id","prompt","native","assembly","family"):
                if key not in row:
                    raise ValueError(f"{path}:{i}: missing {key}")
            rows.append(row)
    return rows


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(engine, optimizer, sampler, steps, history, out, meta):
    out.mkdir(parents=True, exist_ok=True)
    data = {"spec":engine.spec(), "steps":steps, "sampler":sampler.getstate(),
            "parameters":{k:v.detach().cpu() for k,v in engine.trainable().items()},
            "optimizer":optimizer.state_dict(), "history":history, "metadata":meta}
    temp = out / (".adapter."+str(os.getpid())+".tmp")
    torch.save(data, temp)
    os.replace(temp,out/"adapter.pt")
    info = dict(meta, **engine.spec(), steps=steps, history=history)
    temp_info = out / (".training."+str(os.getpid())+".tmp")
    temp_info.write_text(json.dumps(info,indent=2)+"\n")
    os.replace(temp_info,out/"training.json")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backbone",required=True)
    p.add_argument("--corpus",required=True)
    p.add_argument("--arm",choices=("assembly","native"),required=True)
    p.add_argument("--steps",type=int,default=100)
    p.add_argument("--batch-size",type=int,default=4)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--init",choices=("semantic","random"),default="semantic")
    p.add_argument("--lr",type=float,default=3e-4)
    p.add_argument("--row-lr",type=float,default=3e-3)
    p.add_argument("--rank",type=int,default=8)
    p.add_argument("--alpha",type=int,default=16)
    p.add_argument("--row-rank",type=int,default=16)
    p.add_argument("--max-length",type=int,default=4096,help="reject oversized training examples")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--resume",type=Path)
    p.add_argument("--replay",type=Path,help="additional train-only verified examples")
    p.add_argument("--save-at",default="",help="comma-separated absolute optimizer update numbers")
    p.add_argument("--gradient-checkpointing",action="store_true")
    p.add_argument("--deterministic",action="store_true",help="require deterministic CUDA kernels and math attention for reproducible training")
    args = p.parse_args()
    if args.steps < 1 or args.batch_size < 1 or args.max_length < 2:
        p.error("positive steps/batch size and sequence length >=2 are required")
    if min(args.rank,args.row_rank,args.alpha,args.lr,args.row_lr) <= 0:
        p.error("ranks, alpha and learning rates must be positive")
    if args.deterministic:
        os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        torch.backends.cuda.matmul.allow_tf32=False
    saved = torch.load(_file(args.resume),map_location="cpu",weights_only=True) if args.resume else None
    if (args.out/"adapter.pt").exists() and (args.resume is None or _file(args.resume).resolve()!=(args.out/"adapter.pt").resolve()):
        p.error("destination already contains an adapter; resume it or select a fresh directory")
    args.out.mkdir(exist_ok=True,parents=True)
    cfg = Settings(args.arm,args.init,args.rank,args.alpha,args.row_rank,args.seed)
    if saved:
        cfg = Settings(**saved["spec"]["settings"])
        if cfg.arm != args.arm:
            p.error("resume arm differs from requested arm")
    started = time.monotonic()
    engine = Engine(args.backbone,cfg).train()
    if args.gradient_checkpointing:
        engine.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    params = engine.trainable()
    groups = []
    for is_row,lr in ((False,args.lr),(True,args.row_lr)):
        matching = [v for k,v in params.items() if k.startswith("native.")==is_row]
        if matching:
            groups.append({"params":matching,"lr":lr})
    optimizer = torch.optim.AdamW(groups,weight_decay=.01)
    sampler = random.Random(cfg.seed)
    stats, start_step = [], 0
    if saved:
        load_adapter(engine,saved)
        optimizer.load_state_dict(saved["optimizer"])
        sampler.setstate(saved["sampler"])
        stats, start_step = saved["history"], saved["steps"]
        del saved
    rows = read_rows(args.corpus)
    replay_rows = read_rows(args.replay,replay=True) if args.replay else []
    # The additive replay pool can contain multiple validated responses for a training prompt.
    # Require the prompt and family to belong to the original training cohort.
    train_prompts = {(r["prompt"],r["family"]) for r in rows}
    if any((r["prompt"],r["family"]) not in train_prompts for r in replay_rows):
        raise ValueError("replay includes a prompt outside the training cohort")
    examples = []
    for row in rows + replay_rows:
        sample = engine.training_example(row)
        if len(sample[0]) > min(args.max_length,engine.lm.config.max_position_embeddings):
            raise ValueError(f"training example {row['id']} exceeds context ({len(sample[0])} tokens)")
        examples.append(sample)
    if not examples:
        raise ValueError("no train rows")
    sample_index = list(range(len(examples)))
    trainable = sum(v.numel() for v in params.values())
    meta = {"backbone":str(args.backbone),"training_rows":len(rows),"replay_rows":len(replay_rows),
            "corpus_sha256":file_hash(args.corpus),"replay_sha256":file_hash(args.replay) if args.replay else None,
            "trainable_parameters":trainable,"frozen_parameters":sum(p.numel() for p in engine.parameters() if not p.requires_grad),
            "batch_size":args.batch_size,"learning_rates":[g["lr"] for g in optimizer.param_groups],
            "gradient_checkpointing":args.gradient_checkpointing,"deterministic":args.deterministic, "torch_version":str(torch.__version__),
            "device":str(engine.device),"gpu":torch.cuda.get_device_name() if engine.device.type=="cuda" else None,
            "preparation_s":time.monotonic()-started,"resume_step":start_step,
            "resume_path":str(args.resume) if args.resume else None}
    print(json.dumps({k:v for k,v in meta.items() if k not in ("backbone","resume_path")}),flush=True)
    snapshots = {int(x) for x in args.save_at.split(",") if x}
    train_start = time.monotonic()
    if engine.device.type=="cuda":
        torch.cuda.reset_peak_memory_stats()
    for step in range(start_step+1,start_step+args.steps+1):
        chosen = sampler.sample(sample_index,args.batch_size) if len(examples)>=args.batch_size else sampler.choices(sample_index,k=args.batch_size)
        optimizer.zero_grad(set_to_none=True)
        loss,count = engine.loss([examples[i] for i in chosen])
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(list(params.values()),1.0,error_if_nonfinite=True)
        optimizer.step()
        metric = {"step":step,"loss":float(loss.detach()),"grad_norm":float(norm),"target_tokens":count,
                  "elapsed_s":time.monotonic()-train_start}
        stats.append(metric)
        if step==start_step+1 or step%10==0 or step in snapshots:
            print(json.dumps(metric),flush=True)
        if step in snapshots:
            save(engine,optimizer,sampler,step,stats,args.out/f"step-{step}",meta)
    meta["training_s"]=time.monotonic()-train_start
    target_count = sum(m["target_tokens"] for m in stats if m["step"] > start_step)
    meta["target_tokens_per_s"] = target_count / meta["training_s"]
    meta["examples_per_s"] = args.batch_size * args.steps / meta["training_s"]
    meta["peak_cuda_bytes"]=torch.cuda.max_memory_allocated() if engine.device.type=="cuda" else None
    meta["peak_cuda_reserved_bytes"]=torch.cuda.max_memory_reserved() if engine.device.type=="cuda" else None
    save(engine,optimizer,sampler,start_step+args.steps,stats,args.out,meta)
    print(f"saved adapter and training log to {args.out}",flush=True)


if __name__=="__main__":
    main()
