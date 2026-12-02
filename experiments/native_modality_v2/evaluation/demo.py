"""Generate, inspect, personalize and resume a persistent application using fresh model outputs."""
import argparse
import gc
import importlib.util
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile

from run import V1, V2, numeric_guard, read_rows, sha


def verify_frames(row, state, pixels, frames):
    from data.benchmark import expected
    for frame in frames:
        expected(row,state,pixels,frame["frame"]*1000//60,frame["keys"])
        if (frame["status"] or sha(pixels)!=frame["pixel_sha256"]
                or sha(state)!=frame["arena_sha256"]):
            raise ValueError(f"frame {frame['frame']} differed from the independent specification")


def sample(args, row, work, report):
    from data.benchmark import verify
    from edit_control import apply_words
    from interactive.control import request_word
    from kernel import Op
    from modeling import load_for_inference
    import torch

    spec = importlib.util.spec_from_file_location("reflex_v2_native_terminal",V1/"terminal.py")
    terminal = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(terminal)
    session = terminal.Session(work/"apps.sqlite")
    builder = load_for_inference(args.backbone,args.adapter,"native")
    with numeric_guard(builder) as forbidden:
        installed = session.new(builder,row["prompt"],args,work/"new")
    report["disabled_text_interfaces"]=forbidden
    code = (work/"new/program.bin").read_bytes()
    report["installed_version"]=installed.version
    report["hidden_verification"]=verify(row,code,hidden=True)
    if not report["hidden_verification"]["functional_pass"]:
        raise ValueError("freshly generated application failed hidden functional verification")
    del builder
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    states = bytearray(65536)
    struct.pack_into("<II",states,0,args.a,args.b)
    pixels = bytearray(76800)
    verify_frames(row,states,pixels,session.steps([0,2],work/"new"))

    editor = load_for_inference(args.backbone,args.edit_adapter,"native")
    with numeric_guard(editor):
        read = request_word(editor,session,"Read A.",operation="read")
        report["inspection"]=read
        if (not read["ok"] or read["applied"] or read["decoded"]["offset"]!=0
                or read["after"]!=int.from_bytes(states[:4],"little")):
            raise ValueError("fresh inspection did not return the current input A")
        edit = request_word(editor,session,"Set A to 7.",operation="write",observation=read)
        report["observation_input_ids"]=edit["observation_input_ids"]
        report["modification"]=edit
    if (not edit["ok"] or not edit["applied"] or edit["decoded"]["offset"]!=0 or
            edit["after"]!=7 or edit["before"]==7):
        raise ValueError("the model did not perform the requested change")
    before_invalid = session.read(1,0,65536)
    stale = apply_words(session,edit["generated_ids"],read["version"])
    report["stale_retry"]=stale
    if (stale["applied"] or stale["ok"] or "STALE" not in stale.get("error","")
            or session.request(Op.OBSERVE).version!=edit["version"]
            or session.read(1,0,65536)!=before_invalid):
        raise ValueError("a stale modification was not rejected atomically")
    cf_state,cf_pixels = states.copy(),pixels.copy()
    struct.pack_into("<I",states,0,7)
    if bytes(states)!=before_invalid:
        raise ValueError("the modification changed data outside the requested field")

    # Resume in a fresh interpreter with no model or adapter arguments. Only the
    # temporary capability ticket and SQLite file cross the process boundary.
    subprocess.run([sys.executable,str(V1/"terminal.py"),"--db",str(work/"apps.sqlite"),
                    "--resume",str(work/"new/app.ticket"),"--artifact-dir",str(work/"resume"),
                    "--keys","0,16,2","--steps","3"],check=True)
    frames = [json.loads(line) for line in (work/"resume/frames.jsonl").read_text().splitlines()]
    verify_frames(row,states,pixels,frames)
    if json.loads((work/"resume/resume.json").read_text())["model_loaded"]:
        raise ValueError("resumed process loaded a model")
    from data.benchmark import expected
    effects = []
    for frame in frames:
        expected(row,cf_state,cf_pixels,frame["frame"]*1000//60,frame["keys"])
        effects.append(sha(cf_pixels)!=frame["pixel_sha256"])
    report["counterfactual_visual_change"]=effects
    report["resumed_frames_verified"]=len(frames)
    if not any(effects):
        raise ValueError("changing A had no independently verified visual effect on this run")
    report["functional_pass"]=True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backbone",required=True)
    p.add_argument("--adapter",type=Path,required=True)
    p.add_argument("--edit-adapter",type=Path,default=V1/"adapters/edit.safetensors")
    p.add_argument("--corpus",type=Path,default=V2/"data/verified.jsonl")
    p.add_argument("--id",required=True)
    p.add_argument("--max-tokens",type=int,default=256)
    p.add_argument("--a",type=int,default=1)
    p.add_argument("--b",type=int,default=3)
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    args.writable_offset,args.writable_bytes = 0,4
    row = next((r for r in read_rows(args.corpus) if r["id"]==args.id), None)
    if row is None:
        p.error("unknown corpus task")
    args.out.mkdir(parents=True,exist_ok=False)
    report=dict(id=row["id"],split=row["split"],prompt=row["prompt"],adapter=str(args.adapter),
                edit_adapter=str(args.edit_adapter),fresh_generation=True,functional_pass=False)
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp)
        try:
            sample(args,row,path,report)
        except Exception as error:
            report["error"]=str(error)
            raise
        finally:
            for name in ("new","resume"):
                if (path/name).is_dir():
                    shutil.copytree(path/name,args.out/name,ignore=shutil.ignore_patterns("*.ticket"))
            (args.out/"verification.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report))


if __name__=="__main__":
    main()
