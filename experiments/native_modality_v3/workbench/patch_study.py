"""One fixed observed-block continuation, paired kernel tests, and a distinct live demo."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import struct
import sys
import tempfile
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from workbench import paths
from workbench.bench import verify
from workbench.demo import attempt_formula, example_inputs
from workbench.patch_pairs import build,PAIR_SEED,UPDATES
from workbench.runtime import Workbench,TICKET,initial_memory,json_file,load_engine,observed_block_input,sha
from kernel import Op,Status
import kernel_adapter
from native_path import wire,link_stream


def hash_file(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def load_pairs(corpus):
    rows,train,test,manifest=build(corpus)
    expected=json.loads((paths.HERE/"patch_split.json").read_text())
    if manifest!=expected:raise ValueError("workbench patch split differs from its frozen manifest")
    return rows,train,test,manifest


def deterministic_cuda():
    import torch
    os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.matmul.allow_tf32=False


def train_adapter(args,rows,pairs):
    import torch
    from modeling import Engine,Settings,read_inference_adapter,load_adapter
    from export_adapter import export
    saved=read_inference_adapter(args.adapter)
    if saved["spec"]["settings"]["arm"]!="native" or not saved.get("anchors"):
        raise ValueError("a bundled numerical adapter is required")
    model=Engine(args.backbone,Settings(**saved["spec"]["settings"]),anchors=saved["anchors"]).train()
    load_adapter(model,saved)
    torch.manual_seed(PAIR_SEED)
    sampler=random.Random(PAIR_SEED)
    params=model.trainable()
    groups=[{"params":[p for k,p in params.items() if k.startswith("native.")==native],"lr":rate}
            for native,rate in ((False,1e-4),(True,1e-3))]
    opt=torch.optim.AdamW(groups,weight_decay=.01)
    bank=[]
    for pair in pairs:
        target=rows[pair["target"]]
        with observed_block_input(model,pair["observed"]):
            full=model.training_example(target)
            relative=model.training_example(dict(target,prompt=pair["prompt"]))
        bank.append((full,relative))
    history=[]
    on_gpu=model.device.type=="cuda"
    if on_gpu:torch.cuda.reset_peak_memory_stats()
    start=time.monotonic()
    for step in range(1,UPDATES+1):
        ids=sampler.sample(range(len(pairs)),4)
        batch=[bank[i][int(position>0)] for position,i in enumerate(ids)]
        opt.zero_grad(set_to_none=True)
        loss,tokens=model.loss(batch)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(list(params.values()),1.,error_if_nonfinite=True)
        opt.step()
        history.append(dict(step=step,loss=loss.item(),grad_norm=float(norm),target_tokens=tokens,pair_indices=ids))
        if step%50==0:print("patch update",step,"loss",round(loss.item(),5),flush=True)
    if on_gpu:torch.cuda.synchronize()
    elapsed=time.monotonic()-start
    metadata=dict(method="observed_block_patch",seed=PAIR_SEED,source_adapter_sha256=hash_file(args.adapter),
                  corpus_sha256=hash_file(args.corpus),updates=UPDATES,training_pairs=len(pairs),batch_size=4,
                  gpu=torch.cuda.get_device_name() if on_gpu else None,
                  peak_cuda_bytes=torch.cuda.max_memory_allocated() if on_gpu else None,
                  trainable_parameters=sum(p.numel() for p in params.values()),elapsed_s=elapsed,
                  target_tokens=sum(r["target_tokens"] for r in history))
    metadata["target_tokens_per_s"]=metadata["target_tokens"]/elapsed
    checkpoint=args.checkpoint_dir/"adapter.pt"
    args.checkpoint_dir.mkdir(parents=True,exist_ok=False)
    torch.save(dict(spec=model.spec(),steps=UPDATES,parameters={k:v.detach().cpu() for k,v in params.items()},
                    optimizer=opt.state_dict(),sampler=sampler.getstate(),history=history,metadata=metadata,
                    anchors=saved["anchors"]),checkpoint)
    export(checkpoint,args.export)
    json_file(args.out/"training.json",dict(**metadata,history=history,checkpoint_sha256=hash_file(checkpoint),
                                             exported_sha256=hash_file(args.export)))
    return metadata


def fixture(desk,row,folder):
    """Install a labelled offline reference solely for the paired transition benchmark."""
    words=row["native"]
    a,b=example_inputs(row)
    reply=kernel_adapter.install(desk.store,words,initial=initial_memory(a,b,65536),grant=(0,16))
    if reply.status!=Status.OK:raise ValueError("reference installation failed")
    desk.ticket=TICKET.pack(reply.program,reply.body)
    stream=wire.from_symbols(words)
    (folder/"program.rabi").write_bytes(stream)
    json_file(folder/"source.json",dict(source="offline_reference",id=row["id"],native=words,
                                       code_sha256=sha(link_stream(stream))))


def warm(desk,source):
    if source["family"]=="wb_files":
        volume=desk.allocate_volume(1024)
        desk.mount_volume(volume,128)
    return desk.event(16,10,7)


def paired(folder,engine,rows,tests):
    result=[]
    folder.mkdir()
    with tempfile.TemporaryDirectory() as tmp:
        desk=Workbench(tmp)
        for i,pair in enumerate(tests):
            dest=folder/f"{i:02}"
            dest.mkdir()
            src,target=rows[pair["source"]],rows[pair["target"]]
            fixture(desk,src,dest)
            report=dict(source="offline_reference",source_id=src["id"],target_id=target["id"],warm=warm(desk,src))
            attempt_formula(desk,engine,target,dest,report,384,handle=pair["handle"],request=pair["prompt"])
            p=report["executable_modification"]
            if p.get("observed_block_ids")!=pair["observed"]:
                raise RuntimeError("runtime observed block differs from the frozen source")
            json_file(dest/"verification.json",report)
            emitted=None
            candidate=p.get("generation") or {}
            if candidate.get("stop_reason")=="commit":
                try:
                    block=wire.split_blocks(wire.from_symbols(candidate["ids"]))[p["handle"]]
                    emitted=sha(block)
                except (KeyError,ValueError):
                    pass
            result.append(dict(trial=i,source=src["id"],target=target["id"],applied=p["applied"],
                               rolled_back=p["rolled_back"],success=p["success"],error=p.get("error"),
                               symbols=len((p.get("generation") or {}).get("ids",[])),
                               forwards=p.get("forward_calls"),request=pair["prompt"],emitted_block_sha256=emitted))
            print(folder.name,i,p["success"],p.get("error"),flush=True)
    shared=[]
    for prompt in sorted({r["request"] for r in result}):
        matched=[r for r in result if r["request"]==prompt]
        if len(matched)<2:continue
        blocks=[r["emitted_block_sha256"] for r in matched]
        shared.append(dict(request=prompt,trials=[r["trial"] for r in matched],all_pass=all(r["success"] for r in matched),
                           different_complete_blocks=(len(set(blocks))>1) if all(blocks) else None))
    return dict(attempted=len(result),passed=sum(r["success"] for r in result),trials=result,
                same_request_different_sources=shared)


def live(args,creator,patcher,rows,pair):
    folder=args.out/"live"
    folder.mkdir()
    src,dst=rows[pair["source"]],rows[pair["target"]]
    result=dict(source="fresh_native_model",source_id=src["id"],target_id=dst["id"],
                creator_sha256=hash_file(args.creator or args.adapter),patcher_sha256=hash_file(args.export),
                creation_success=False)
    with tempfile.TemporaryDirectory() as tmp:
        desk=Workbench(tmp)
        try:
            a,b=example_inputs(src)
            app=desk.create(creator,src["prompt"],folder,a=a,b=b,max_tokens=384)
            check=verify(src,(folder/"program.bin").read_bytes(),hidden=True,seed=240617)
            result["creation_check"]=check
            if check["functional_pass"]:
                result["creation_success"]=True
                obs=warm(desk,src)
                result["warm"]=obs
                result["product_value"]=struct.unpack("<I",desk.read(1,src["oracle"]["dst"],4))[0]
                desk.picture(folder/"before.png")
                attempt_formula(desk,patcher,dst,folder,result,384,handle=pair["handle"],request=pair["prompt"])
                if result["executable_modification"]["success"]:
                    result["sum_value"]=struct.unpack("<I",desk.read(1,dst["oracle"]["dst"],4))[0]
                    desk.picture(folder/"after.png")
                    import subprocess
                    resumed=subprocess.check_output([sys.executable,str(paths.HERE/"console.py"),"--root",tmp,
                                         "--resume",str(app),"--event","0","0","0","0"],text=True)
                    after=json.loads(resumed)
                    # For a fixed A+B with no event changes these two hashes stay constant.
                    prior=result["executable_modification"]["resumed_frame"]
                    if (after["model_loaded"] or after["neural_modules"] or after["event"]["pixel_sha256"]!=prior["pixel_sha256"]
                        or after["event"]["state_sha256"]!=prior["state_sha256"]):
                        raise ValueError("model-free patched formula differed after restart")
                    result["restart"]=after
        except Exception as exc:
            result["error"]=str(exc)
    json_file(folder/"verification.json",result)
    return dict(creation=result["creation_success"],patch_attempted="executable_modification" in result,
                patched=result.get("executable_modification",{}).get("success",False),
                resumed_model_free="restart" in result)


def run(args):
    deterministic_cuda()
    import torch
    if not torch.cuda.is_available():raise RuntimeError("the measured patch study requires CUDA")
    rows,pairs,tests,manifest=load_pairs(args.corpus)
    if (args.checkpoint_dir.exists() or args.export.exists() or args.out.exists()):
        raise ValueError("choose fresh output, adapter and checkpoint paths")
    args.out.mkdir(parents=True)
    json_file(args.out/"protocol.json",dict(pair_sha256=manifest["pair_sha256"],baseline_sha256=hash_file(args.adapter),
                                            steps=UPDATES,seed=PAIR_SEED))
    base=load_engine(args.backbone,args.adapter)
    baseline=paired(args.out/"baseline",base,rows,tests)
    json_file(args.out/"baseline.json",baseline)
    del base
    gc.collect();torch.cuda.empty_cache()
    train_adapter(args,rows,pairs)
    gc.collect();torch.cuda.empty_cache()
    patcher=load_engine(args.backbone,args.export)
    adapted=paired(args.out/"adapted",patcher,rows,tests)
    json_file(args.out/"adapted.json",adapted)
    creator=load_engine(args.backbone,args.creator or args.adapter)
    actual=live(args,creator,patcher,rows,tests[0])
    paired_outcomes={"both":0,"baseline_only":0,"adapted_only":0,"neither":0}
    for b,a in zip(baseline["trials"],adapted["trials"],strict=True):
        key={(True,True):"both",(True,False):"baseline_only",(False,True):"adapted_only",(False,False):"neither"}
        paired_outcomes[key[b["success"],a["success"]]]+=1
    summary=dict(baseline=baseline,adapted=adapted,paired_outcomes=paired_outcomes,live=actual,
                 protocol_sha256=manifest["pair_sha256"])
    json_file(args.out/"summary.json",summary)
    print("patches",baseline["passed"],adapted["passed"],"/",len(tests),"live",actual,flush=True)


def must(value,message):
    if not value:raise ValueError(message)


def same_event(now,old):
    for k in ("frame","version","ended","state_sha256","pixel_sha256"):
        must(now[k]==old[k],"event replay mismatch: "+k)


def replay_patch(desk,source_stream,target,p,dest):
    must(p["attempted"] and p["target_id"]==target["id"],"invalid target or omitted attempt")
    h=p["handle"]
    v=desk.request(Op.OBSERVE).version
    original=desk.request(Op.GET_BLOCK,struct.pack("<H",h),v).body
    before=desk.read(1,0,65536),desk.read(2,0,76800)
    must(p["prior_version"]==v and original==wire.pack(p["observed_block_ids"]),"wrong source block")
    gen=p.get("generation")
    if gen is None:
        must(not p["success"] and not p["applied"] and p.get("error"),"unrecorded successful output")
        return False
    applied=False
    try:
        if gen["stop_reason"]!="commit" or "raw" in gen or "source" in gen:raise ValueError("uncommitted")
        candidate=wire.split_blocks(wire.from_symbols(gen["ids"]))[h]
        if candidate==original:raise ValueError("unchanged")
        body=struct.pack("<H",h)+candidate
        desk.request(Op.VALIDATE_BLOCK,body,v)
        installed=desk.request(Op.PATCH_BLOCK,body,v)
        applied=True
    except (ValueError,KeyError):
        pass
    must(applied==p["applied"],"kernel installation outcome differs")
    if not applied:
        must(not p["success"] and not p["rolled_back"] and desk.request(Op.OBSERVE).version==v,
             "invalid/rejected patch was counted")
        return False
    stream=wire.replace_block(source_stream,h,candidate)
    stored=desk.request(Op.GET_BLOCK,struct.pack("<H",h),installed.version).body
    must(stored==candidate and installed.version==p["version"],"persisted block differs")
    preserved=before==(desk.read(1,0,65536),desk.read(2,0,76800))
    must(preserved==p["state_preserved"],"state preservation differs")
    correct=verify(target,link_stream(stream),hidden=True,seed=240617)
    must(correct["functional_pass"]==p["behavior"]["functional_pass"] and correct["frames"]==p["behavior"]["frames"],
         "hidden functional result differs")
    if p["rolled_back"]:
        desk.request(Op.ROLLBACK,version=installed.version)
        must(desk.request(Op.GET_BLOCK,struct.pack("<H",h)).body==original,"rollback changed original block")
        must(before==(desk.read(1,0,65536),desk.read(2,0,76800)) and not p["success"],"rollback outcome")
        return False
    must(preserved and correct["functional_pass"] and p["success"],"unverified published patch")
    must((dest/"patched.rabi").read_bytes()==stream,"patched bytes differ")
    same_event(desk.event(0,0,0),p["resumed_frame"])
    return True


def replay(args):
    rows,_,tests,manifest=load_pairs(args.corpus)
    summary=json.loads((args.out/"summary.json").read_text())
    must(manifest["pair_sha256"]==summary["protocol_sha256"],"wrong frozen split")
    recap={}
    for arm in ("baseline","adapted"):
        passed=0
        with tempfile.TemporaryDirectory() as tmp:
            desk=Workbench(tmp)
            for i,pair in enumerate(tests):
                dest=args.out/arm/f"{i:02}"
                proof=json.loads((dest/"verification.json").read_text())
                fixture_data=json.loads((dest/"source.json").read_text())
                src,dst=rows[pair["source"]],rows[pair["target"]]
                must(proof["source"]=="offline_reference" and fixture_data["native"]==src["native"],"fixture provenance")
                stream=wire.from_symbols(src["native"])
                must(stream==(dest/"program.rabi").read_bytes(),"fixture stream")
                work=Path(tmp)/f"fixture-{i}"
                work.mkdir()
                fixture(desk,src,work)
                same_event(warm(desk,src),proof["warm"])
                ok=replay_patch(desk,stream,dst,proof["executable_modification"],dest)
                must(summary[arm]["trials"][i]["success"]==ok,"summary differs")
                passed+=int(ok)
        must(summary[arm]["attempted"]==len(tests) and summary[arm]["passed"]==passed,"paired results incomplete")
        recap[arm]=passed
    dest=args.out/"live"
    liveproof=json.loads((dest/"verification.json").read_text())
    original=json.loads((dest/"generation.json").read_text())
    src,dst=rows[tests[0]["source"]],rows[tests[0]["target"]]
    must(original["source"]=="fresh_native_model" and original["prompt"]==src["prompt"],"live provenance")
    with tempfile.TemporaryDirectory() as tmp:
        desk=Workbench(tmp)
        g=original.get("generation")
        valid=bool(g and g["stop_reason"]=="commit")
        if valid:
            reply=kernel_adapter.install(desk.store,g["ids"],initial=initial_memory(*example_inputs(src),65536),grant=(0,16))
            valid=reply.status==Status.OK
        must(valid==original["installed"],"live install differs")
        correct=False
        patched=False
        if valid:
            desk.ticket=TICKET.pack(reply.program,reply.body)
            stream=wire.from_symbols(g["ids"])
            must(stream==(dest/"program.rabi").read_bytes() and link_stream(stream)==(dest/"program.bin").read_bytes(),"live image differs")
            correct=verify(src,link_stream(stream),hidden=True,seed=240617)["functional_pass"]
            if correct:
                same_event(warm(desk,src),liveproof["warm"])
                from PIL import Image
                before=Image.frombytes("RGB",(160,120),desk.read(2,0,76800),"raw","BGRX")
                with Image.open(dest/"before.png") as original_png:
                    must(before.tobytes()==original_png.convert("RGB").tobytes(),"initial screenshot differs")
                patched=replay_patch(desk,stream,dst,liveproof["executable_modification"],dest)
                if patched:
                    from PIL import Image
                    screen=Image.frombytes("RGB",(160,120),desk.read(2,0,76800),"raw","BGRX")
                    with Image.open(dest/"after.png") as original_png:
                        must(screen.tobytes()==original_png.convert("RGB").tobytes(),"patched screenshot differs")
                    same_event(desk.event(0,0,0),liveproof["restart"]["event"])
        must(correct==summary["live"]["creation"] and patched==summary["live"]["patched"],"live score differs")
    recap["live"]=summary["live"]
    print(json.dumps(recap),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    modes=p.add_subparsers(dest="mode",required=True)
    for mode in ("run","replay"):
        q=modes.add_parser(mode)
        q.add_argument("--corpus",type=Path,required=True)
        q.add_argument("--out",type=Path,required=True)
        if mode=="run":
            q.add_argument("--backbone",required=True)
            q.add_argument("--adapter",type=Path,required=True,help="frozen selected primary numerical export")
            q.add_argument("--creator",type=Path,help="optional declared construction adapter for the separate live demo")
            q.add_argument("--export",type=Path,required=True)
            q.add_argument("--checkpoint-dir",type=Path,required=True)
    args=p.parse_args()
    if args.mode=="run":run(args)
    else:replay(args)
