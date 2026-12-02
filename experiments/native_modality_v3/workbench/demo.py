"""Fresh workbench generation, black-box verification, personalization and process restart."""
import argparse
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from workbench import paths
from workbench.bench import transition,verify,word
from kernel import Op
from native_path import link_stream,wire
from workbench.runtime import Workbench,load_engine,initial_memory,json_file,sha

REQUESTS = ("wb.calculator.double_sum.0","wb.drawing.subtract.0","wb.files.exchange.0",
            "wb.calculator.product.0","wb.drawing.paint.0","wb.files.rename.1")


def example_inputs(row):
    # The drawing probe uses visible blue ink. These are operator inputs to a
    # fresh program, separate from the independently randomized verifier.
    return (0x2189cc,7) if row["oracle"]["category"]=="drawing" else (5,7)


def play(desk,row,app,folder,binder,reader,report=None):
    """Compare every committed frame to a separate specification, including after restart."""
    state=bytearray(initial_memory(*example_inputs(row),65536))
    pixels=bytearray(76800)
    spec=row["oracle"]
    if report is None:
        report={}
    report.update(frames=[],journal=[],model_edits=[],resumed_model_free=False)
    volume=None
    recording=[]
    if spec["category"]=="files":
        volume=desk.allocate_volume(1024)
        mount=desk.mount_volume(volume,128)
        report["journal"].append(dict(op="volume_mount",size=1024,offset=128,version=mount["version"]))
    def event(key,x,y,char=0,resume=False):
        if resume:
            command=[sys.executable,str(paths.HERE/"console.py"),"--root",str(desk.root),
                     "--resume",str(app),"--event",*map(str,(key,x,y,char))]
            reply=json.loads(subprocess.check_output(command,text=True))
            if reply["model_loaded"] or reply["neural_modules"]:
                raise RuntimeError("fresh resume process loaded a neural module")
            report["resume_neural_modules"]=reply["neural_modules"]
            obs=reply["event"]
            report["resumed_model_free"]=True
        else:obs=desk.event(key,x,y,char)
        struct.pack_into("<II",state,8,160*y+x,char)
        transition(spec,state,pixels,key)
        if obs["state_sha256"]!=sha(state) or obs["pixel_sha256"]!=sha(pixels):
            raise ValueError("persisted frame differs from independent state law")
        if volume is not None:
            v,data=desk.volume_snapshot(volume)
            if data!=state[128:1152]:raise ValueError("published volume bytes differ from guest state law")
            obs.update(volume_revision=v,volume_sha256=sha(data))
        if spec["category"]=="drawing":
            from PIL import Image
            recording.append(Image.frombytes("RGB",(160,120),desk.read(2,0,76800),"raw","BGRX"))
        report["frames"].append(obs)
        report["journal"].append(dict(op="event",observation=obs))
    def human_input(a,b):
        desk.inputs(a,b)
        report["journal"].append(dict(op="input",a=a,b=b))
        struct.pack_into("<II",state,0,a,b)
    # Enter two distinct letters as four-byte names for the file case. All I/O
    # below goes through the same general word/event interface as the console.
    if spec["category"]=="files":
        human_input(int.from_bytes(b"NOTE","little"),21)
        event(16,0,0)
        human_input(int.from_bytes(b"LIST","little"),34)
        event(16,1,0)
        event(0,0,0)
    elif spec["category"]=="drawing":
        for i in range(24):event(16,42+i,54+abs(12-i))
    else:
        for i in range(3):event(16,12+i,10)
    desk.picture(folder/"before.png")
    report["journal"].append(dict(op="snapshot",file="before.png"))
    old_state,old_pixels=bytes(state),bytes(pixels)
    if binder is None:
        report["personalization_status"]="binder not supplied"
    else:
        target=0xff00ff if spec["category"]=="drawing" else 137
        prompt=f"Set A to {target}."
        report.update(personalization_attempted=True,modification_success=False)
        read=desk.model_read(reader,"Read A.")
        report["inspection"]=read
        report["journal"].append(dict(op="read_model",receipt=read))
        if not (read["ok"] and read["decoded"]["offset"]==0 and read["after"]==word(state,0)):
            report["personalization_status"]="model failed to inspect A"
            report["modification_success"]=False
        else:
            record=dict(request=prompt,attempted=True)
            report["model_edits"].append(record)
            scope,packet,edit=desk.personalize(binder,prompt,read)
            record["receipt"]=edit
            report["journal"].append(dict(op="bind",request=prompt,receipt=edit))
            observed=desk.read(1,0,len(state))
            edited=bytearray(state)
            struct.pack_into("<I",edited,0,target)
            from binding.runtime import Action,FIELD,INTEGER,COMMIT
            correct_selection=edit.get("words")==[int(Action.SET),FIELD,INTEGER,COMMIT]
            success=(edit.get("ok") is True and edit.get("applied") is True and correct_selection and
                     observed==edited and desk.read(2,0,len(pixels))==old_pixels)
            report["requested_write_selected"]=correct_selection
            report.update(modification_success=success,unchanged_outside_word=observed[4:]==old_state[4:],
                          canvas_preserved=desk.read(2,0,len(pixels))==old_pixels)
            if not success:
                report["personalization_status"]="wrong model edit or kernel rejection"
                if edit.get("applied"):
                    desk.request(Op.ROLLBACK,version=desk.request(Op.OBSERVE).version)
                    report["journal"].append(dict(op="rollback"))
                    if desk.read(1,0,len(state))!=old_state:raise ValueError("failed edit rollback changed state")
            else:
                state[:]=edited
                # Reuse the consumed or stale packet; the real guard must reject it.
                from binding.runtime import apply
                version=desk.request(Op.OBSERVE).version
                try:again=apply(desk,scope,packet)
                except ValueError as e:again=dict(ok=False,applied=False,error=str(e))
                if again.get("applied") or desk.request(Op.OBSERVE).version!=version or desk.read(1,0,len(state))!=state:
                    raise ValueError("replayed edit was not rejected atomically")
                report["journal"].append(dict(op="stale_retry",receipt=again))
                report.update(stale_retry=again,personalization_status="edited")
    if spec["category"]=="files":
        event(spec["mask"],0,0,resume=True)
        event(0,1,0)
        report["volume_persisted_after_restart"]=True
        report["directory"]=[dict(name=word(state,spec["base"]+8*i),contents=word(state,spec["base"]+8*i+4))
                             for i in range(spec["n"])]
    elif spec["category"]=="drawing":
        for i in range(24):
            event(16,66+i,54+abs(12-i),resume=i==0)
    else:
        event(16,15,10,resume=True)
        event(16,16,10)
    desk.picture(folder/"after.png")
    report["journal"].append(dict(op="snapshot",file="after.png"))
    if recording:
        recording[0].save(folder/"drawing.gif",save_all=True,append_images=recording[1:],
                          duration=80,loop=0,disposal=1)
    report.update(final_frame_verified=True,final_word_a=word(state,0),final_word_b=word(state,4))
    return report


def attempt_formula(desk, engine, target, dest, result, max_tokens, *, handle=1, request=None):
    """Keep the original attempt in the denominator even if generation or validation raises."""
    receipt = dict(attempted=True, applied=False, rolled_back=False, success=False,
                   state_preserved=None, behavior=None, handle=handle, target_id=target["id"],
                   request=request if request is not None else target["prompt"])
    result["executable_modification"] = receipt
    json_file(dest/"verification.json",result)
    before = None
    original = None
    try:
        before = desk.read(1,0,65536),desk.read(2,0,76800)
        original = (dest/"program.rabi").read_bytes()
        receipt.update(desk.patch_program(engine,handle,receipt["request"],max_tokens=max_tokens))
        if not receipt["applied"]:
            return
        block = bytes.fromhex(receipt["replacement_hex"])
        stream = wire.replace_block(original,handle,block)
        actual = desk.request(Op.GET_BLOCK,struct.pack("<H",handle),receipt["version"]).body
        if actual != block:
            raise ValueError("installed block differs from the proposed block")
        receipt["state_preserved"] = before == (desk.read(1,0,65536),desk.read(2,0,76800))
        receipt["behavior"] = verify(target,link_stream(stream),hidden=True,seed=240617)
        if not receipt["state_preserved"] or not receipt["behavior"]["functional_pass"]:
            raise ValueError("patch failed state preservation or independent behavior verification")
        expected_state, expected_pixels = bytearray(before[0]),bytearray(before[1])
        struct.pack_into("<II",expected_state,8,0,0)
        transition(target["oracle"],expected_state,expected_pixels,0)
        frame = desk.event(0,0,0)
        receipt["resumed_frame"] = frame
        if frame["state_sha256"]!=sha(expected_state) or frame["pixel_sha256"]!=sha(expected_pixels):
            raise ValueError("resumed application did not execute the requested formula")
        (dest/"patched.rabi").write_bytes(stream)
        receipt["success"] = True
    except Exception as exc:
        # Framing/installation refusal, semantic failure and rollback all remain
        # explicit negative results. Rollback after publication is revision-pinned.
        receipt["error"] = str(exc)
        if receipt["applied"]:
            revision = receipt.get("resumed_frame",{}).get("version", receipt.get("version"))
            try:
                desk.request(Op.ROLLBACK,version=revision)
                receipt["rolled_back"] = True
                restored = desk.request(Op.GET_BLOCK,struct.pack("<H",handle)).body
                if (restored != wire.split_blocks(original)[handle] or
                        before != (desk.read(1,0,65536),desk.read(2,0,76800))):
                    raise ValueError("original block or state did not survive rollback")
            except Exception as rollback_error:
                receipt["rollback_error"] = str(rollback_error)


def run(args):
    with args.corpus.open() as f:
        rows={r["id"]:r for r in map(json.loads,f) if r["id"].startswith("wb.")}
    ids=list(args.ids or REQUESTS)
    if any(i not in rows for i in ids):raise ValueError("missing requested workbench program")
    args.out.mkdir(parents=True,exist_ok=False)
    engine=load_engine(args.backbone,args.adapter)
    binder=reader=None
    if args.binder:
        from binding.selector import load
        binder=load(args.binder)
        reader=load_engine(args.backbone,paths.V1/"adapters/edit.safetensors")
    index=[]
    patch_attempted=False
    with tempfile.TemporaryDirectory() as tmp:
        desk=Workbench(tmp)
        if desk.tickets():raise RuntimeError("workbench did not start empty")
        for task in ids:
            row=rows[task]
            dest=args.out/task
            result=dict(id=task,split=row["split"],prompt=row["prompt"],fresh_generation=True,
                        category=row["oracle"]["category"],creation_success=False)
            try:
                a,b=example_inputs(row)
                app=desk.create(engine,row["prompt"],dest,a=a,b=b,max_tokens=args.max_tokens)
                image=(dest/"program.bin").read_bytes()
                check=verify(row,image,hidden=True,seed=240617)
                result["behavior"]=check
                if check["functional_pass"]:
                    result["creation_success"]=True
                    play(desk,row,app,dest,binder,reader,report=result)
                    # A second, independently generated calculator law is requested
                    # after state personalization. Only its first block may be applied.
                    if row["oracle"]["category"]=="calculator" and not patch_attempted:
                        patch_attempted=True
                        target=rows["wb.calculator.sum.0"]
                        if task==target["id"]:target=rows["wb.calculator.product.0"]
                        attempt_formula(desk,engine,target,dest,result,args.max_tokens)
            except Exception as exc:
                result["error_type"]=type(exc).__name__
                result["error"]=str(exc)
            json_file(dest/"verification.json",result)
            index.append(dict(id=task,split=row["split"],category=result["category"],
                              creation=result["creation_success"],personalization=result.get("modification_success"),
                              personalization_attempted=result.get("personalization_attempted",False),
                              model_free=result.get("resumed_model_free",False),
                              executable_attempted="executable_modification" in result,
                              executable=result.get("executable_modification",{}).get("success")))
            print(json.dumps(index[-1]),flush=True)
    json_file(args.out/"summary.json",dict(source="fresh_native_generation",initial_apps=0,attempts=index,
                                          backbone=args.backbone,adapter=str(args.adapter),binder=str(args.binder)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backbone",required=True)
    p.add_argument("--adapter",type=Path,required=True)
    p.add_argument("--binder",type=Path)
    p.add_argument("--corpus",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--max-tokens",type=int,default=384)
    p.add_argument("--ids",nargs="+")
    run(p.parse_args())
