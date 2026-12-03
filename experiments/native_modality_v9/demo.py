"""Fresh natural-language terminal session. No inference, gold actions, or fixture on the host."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from .guest.transport import Terminal,command


def numbers(lines,tag):
    return [[int(n,0) for n in line.split()[1:]] for line in lines if line.startswith(tag+" ")]


def guard(image):
    launches=[]
    expected=command(image)
    def audit(event,args):
        if event=="subprocess.Popen":
            if launches or list(args[1])!=expected:raise RuntimeError("unexpected child process")
            launches.append(Path(args[0]).name)
        if event.startswith("socket.") or event in ("os.exec","os.posix_spawn","os.system"):
            raise RuntimeError("external transport disabled")
        if event=="import" and str(args[0]).split(".")[0] in ("torch","numpy","transformers","safetensors"):
            raise RuntimeError("host model modules disabled")
    assert not {"torch","numpy","transformers","safetensors"}.intersection(sys.modules)
    sys.addaudithook(audit)
    return launches


def write_cast(path,rows):
    with path.open("w") as f:
        f.write(json.dumps(dict(version=2,width=132,height=38,title="Reflex v9: protected 64-bit Qwen terminal"))+"\n")
        for r in rows:
            text=("> " if r["direction"]=="human" else "")+r["line"]
            f.write(json.dumps([round(r["ns"]/1e9,6),"o",text+"\r\n"])+"\n")


def run(image,out):
    out.mkdir(parents=True,exist_ok=True)
    launched=guard(image)
    sequence=[
        ("create","Set the batch floor to 23 ms.",True),
        ("relative","Bump the current batch floor up by 13 ms.",True),
        ("bind","Bind this to user input rather than a worker failure.",True),
        ("class","Could you give image work priority?",False),
        ("observed","If image work has priority, set the batch floor to 7 ms; otherwise, set the maximum wait to 7 ms.",False),
        ("failure","Please set the maximum wait to five seconds and leave batching unchanged.",False)]
    records=[]
    with Terminal(image) as device:
        mem=numbers(device.request("/inspect"),"MEMORY")[0]
        assert mem[0]==64 and mem[7]==0
        for label,prompt,wait in sequence:
            t=time.monotonic_ns()
            lines=device.request(prompt)
            wall=time.monotonic_ns()-t
            action=numbers(lines,"ACTION")
            callback=None
            if wait and action and not action[-1][0] and 0<action[-1][3]<=2000:
                callback=numbers([device.wait_event(8)],"EVENT")[0]
            records.append(dict(name=label,prompt=prompt,lines=lines,wall_ms=wall/1e6,callback=callback))
            print(label,numbers(lines,"STATE")[-1],numbers(lines,"ROW"),flush=True)
        checks={str(event):numbers(device.request(f"/probe 3 2 0 {event}"),"ACTION")[0] for event in (4,5,7)}
        device.request("/reset")
        pending=[]
        for text in ("Set the batch floor to 30000 ms.","Set the batch floor to 191 ms."):
            lines=device.request(text)
            pending.append(dict(text=text,lines=lines))
        first,second=[numbers(x["lines"],"ACTION") for x in pending]
        if first and second:
            age=numbers(pending[1]["lines"],"FIELDS")[-1][2]
            resumed=bool(first[-1][3]==30000 and age>191 and second[-1][0]==1)
        else:
            age=None;resumed=False
        device.request("/event")
        if second and numbers(pending[1]["lines"],"STATE")[-1][3]==191:
            pending.append(dict(fresh_event=device.wait_event(8)))
        result=dict(sha256=hashlib.sha256(image.read_bytes()).hexdigest(),boot_ms=device.boot_ns/1e6,
                    calibrated_cycles_per_ms=device.cycles_per_ms,memory=mem,child_launches=launched,
                    qemu_argv=[Path(x).name if i==0 or x==str(image.resolve()) else x for i,x in enumerate(device.command)],
                    explicit_host_model_services=0,cases=records,event_checks=checks,retained_pending=pending,
                    observed_pending_age_after_inference_ms=age,pending_released_under_edit=resumed,transcript=device.transcript)
    assert numbers(records[0]["lines"],"STATE")[-1]==[1,2,0,23,0,0,0] and records[0]["callback"]
    write_cast(out/"standalone.cast",result["transcript"])
    (out/"standalone.json").write_text(json.dumps(result,sort_keys=True,indent=2)+"\n")
    print("Disconnected Qwen guest, pending job retained and released:",resumed,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();run(a.image,a.out)
