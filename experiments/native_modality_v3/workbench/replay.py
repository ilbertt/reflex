"""Reinstall archived model IDs in a disposable kernel, replay observations and compare pixels."""
import argparse
import json
import sys
from pathlib import Path
import struct
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from workbench import paths
from workbench.bench import verify
from kernel import Op, Status
import kernel_adapter
from native_path import link,link_stream,wire
from workbench.runtime import Workbench,initial_memory,sha,TICKET


def must(condition,message):
    if not condition:raise ValueError(message)


def compare_fields(left,right,keys):
    for k in keys:must(left.get(k)==right.get(k),f"replay differs on {k}")


def replay(records,corpus):
    from PIL import Image
    summary=json.loads((records/"summary.json").read_text())
    rows={r["id"]:r for r in map(json.loads,corpus.read_text().splitlines()) if r["id"].startswith("wb.")}
    accepted=resumed=edits=screens=patches=animation_frames=0
    patch_attempts=verified_patches=0
    with tempfile.TemporaryDirectory() as tmp:
        desk=Workbench(tmp)
        for out in summary["attempts"]:
            task=out["id"];folder=records/task
            gen=json.loads((folder/"generation.json").read_text())
            report=json.loads((folder/"verification.json").read_text())
            must(gen["source"]=="fresh_native_model" and gen["prompt"]==rows[task]["prompt"],task)
            output=gen.get("generation")
            if output is None:
                must(not gen["installed"] and not out["creation"],task);continue
            must("raw" not in output and "source" not in output and all(type(x) is int for x in output["ids"]),task)
            if output["stop_reason"]!="commit":
                must(not gen["installed"] and not out["creation"],task);continue
            installed=kernel_adapter.install(desk.store,output["ids"],initial=initial_memory(gen.get("initial_a",5),gen.get("initial_b",7),gen["capacity"]),grant=(0,16))
            must((installed.status==Status.OK)==gen["installed"],task)
            if installed.status!=Status.OK:continue
            desk.ticket=TICKET.pack(installed.program,installed.body)
            stream=wire.from_symbols(output["ids"]);image=link(output["ids"])
            must(stream==(folder/"program.rabi").read_bytes() and image==(folder/"program.bin").read_bytes(),task)
            must(sha(image)==gen["code_sha256"] and sha(stream)==gen["stream_sha256"],task)
            check=verify(rows[task],image,hidden=True,seed=240617)
            compare_fields(check,report["behavior"],("functional_pass","frames"))
            must(check["functional_pass"]==out["creation"],task)
            if not out["creation"]:continue
            accepted+=1
            volume=None
            gif_path=folder/"drawing.gif"
            if gif_path.is_file():
                from PIL import ImageSequence
                with Image.open(gif_path) as gif:
                    animation=[frame.convert("RGB").tobytes() for frame in ImageSequence.Iterator(gif)]
            else:
                animation=[]
            frame_index=0
            for event in report.get("journal",[]):
                op=event["op"]
                if op=="volume_mount":
                    volume=desk.allocate_volume(event["size"])
                    mounted=desk.mount_volume(volume,event["offset"])
                    must(mounted["version"]==event["version"],"volume mount revision")
                elif op=="input":desk.inputs(event["a"],event["b"])
                elif op=="event":
                    old=event["observation"]
                    observed=desk.event(old["keys"],old["x"],old["y"],old["char"])
                    if animation:
                        rgb=Image.frombytes("RGB",(160,120),desk.read(2,0,76800),"raw","BGRX")
                        must(frame_index<len(animation) and animation[frame_index]==rgb.tobytes(),"drawing recording")
                        frame_index+=1
                        animation_frames+=1
                    if volume is not None:
                        ver,data=desk.volume_snapshot(volume)
                        must(ver==old["volume_revision"] and sha(data)==old["volume_sha256"],"volume replay")
                    compare_fields(observed,old,("frame","version","ended","state_sha256","pixel_sha256"))
                elif op=="snapshot":
                    old=Image.open(folder/event["file"]).convert("RGB")
                    img=Image.frombytes("RGB",(160,120),desk.read(2,0,76800),"raw","BGRX")
                    must(old.size==img.size and old.tobytes()==img.tobytes(),event["file"])
                    screens+=1
                elif op=="read_model":
                    from edit_control import apply_words,decode,READ
                    prev=event["receipt"];words=prev["generated_ids"]
                    if prev.get("ok"):
                        must(decode(words).op==READ,"expected saved read operation")
                        now=apply_words(desk,words,desk.request(Op.OBSERVE).version)
                        compare_fields(now,prev,("ok","after","applied","version"))
                elif op=="bind":
                    from binding.runtime import Field,RequestScope,Packet,apply
                    prev=event["receipt"]
                    scope=RequestScope(desk,event["request"],[Field("a",0),Field("b",4)])
                    # Old capabilities are never restored. The disposable caller explicitly
                    # binds archived ordinal choices to the fresh identical request.
                    packet=Packet(scope.nonce,tuple(prev["words"]))
                    now=apply(desk,scope,packet)
                    compare_fields(now,prev,("ok","applied","status","before","after","version"))
                    edits+=1
                elif op=="stale_retry":
                    now=apply(desk,scope,packet)
                    compare_fields(now,event["receipt"],("ok","applied","status"))
                elif op=="rollback":desk.request(Op.ROLLBACK,version=desk.request(Op.OBSERVE).version)
                else:raise ValueError(f"unknown journal operation {op}")
            must(frame_index==len(animation),"recording length")
            resumed+=int(out["model_free"])
            p=report.get("executable_modification")
            attempted=p is not None
            must(out.get("executable_attempted",attempted)==attempted,"patch attempt denominator")
            if attempted:
                patch_attempts+=1
                must(p["attempted"],"missing recorded patch attempt")
                expected=(p["applied"] is True and p["state_preserved"] is True and
                          (p.get("behavior") or {}).get("functional_pass") is True and not p["rolled_back"]
                          and p.get("resumed_frame") is not None and not p.get("error"))
                must(p["success"]==expected and out["executable"]==expected,"incorrect executable result")
            elif out.get("executable") is not None:
                raise ValueError("unattempted patch has a measured outcome")
            if p and p["applied"]:
                candidate=wire.from_symbols(p["generation"]["ids"])
                block=wire.split_blocks(candidate)[p["handle"]]
                must(block.hex()==p["replacement_hex"],"replacement not in recorded generation")
                body=struct.pack("<H",p["handle"])+block
                v=desk.request(Op.OBSERVE).version
                must(v==p["prior_version"],"patch revision")
                desk.request(Op.VALIDATE_BLOCK,body,v)
                desk.request(Op.PATCH_BLOCK,body,v)
                new=wire.replace_block(stream,p["handle"],block)
                check=verify(rows[p["target_id"]],link_stream(new),hidden=True,seed=240617)
                if p.get("behavior") is not None:
                    compare_fields(check,p["behavior"],("functional_pass","frames"))
                if p.get("rolled_back"):
                    desk.request(Op.ROLLBACK,version=desk.request(Op.OBSERVE).version)
                    original=desk.request(Op.GET_BLOCK,struct.pack("<H",p["handle"])).body
                    must(original==wire.split_blocks(stream)[p["handle"]],"rollback block")
                elif p["success"]:
                    must((folder/"patched.rabi").read_bytes()==new,"patched image")
                    frame=desk.event(0,0,0)
                    compare_fields(frame,p["resumed_frame"],("frame","version","ended","state_sha256","pixel_sha256"))
                    verified_patches+=1
                patches+=1
    return dict(attempts=len(summary["attempts"]),verified_programs=accepted,verified_resumed_traces=resumed,
                verified_edits=edits,verified_screenshots=screens,verified_applied_blocks=patches,verified_animation_frames=animation_frames,
                executable_attempts=patch_attempts,verified_executable_successes=verified_patches)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True,help="published demo records directory")
    p.add_argument("--corpus",type=Path,required=True)
    arg=p.parse_args()
    print(json.dumps(replay(arg.out,arg.corpus)))
