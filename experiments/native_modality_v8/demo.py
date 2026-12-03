"""Run a disconnected serial demonstration using only the standard library and QEMU."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

from .machine.transport import Terminal,command

INITIAL = ("Run interactive jobs immediately and first. Batch remaining jobs for at least 20 ms when interactive work is idle. "
           "Override every delay at a maximum age of 5000 ms. Wake on arrivals, timers, completions, resource changes and worker failure.")
EDIT = "Set the maximum wait to 173 ms."
INDEPENDENT = ("Give interactive requests first turn immediately. Batch other work for 20 ms while the interactive queue is empty. "
               "If it stays busy, let those jobs through after five seconds regardless. Watch new work, timers, completions, worker failures and capacity changes.")


def nums(lines,name):
    return [[int(i,0) for i in line.split()[1:]] for line in lines if line.startswith(name+" ")]


def disconnection_guard(image):
    expected=command(image)
    launches=[]
    def audit(event,args):
        if event=="subprocess.Popen":
            if launches or list(args[1])!=expected:
                raise RuntimeError("unexpected child process")
            launches.append(Path(args[0]).name)
        if event.startswith("socket.") or event in ("os.system","os.exec","os.posix_spawn"):
            raise RuntimeError("external transport disabled")
        if event=="import" and str(args[0]).split(".")[0] in ("torch","numpy","transformers","safetensors","requests"):
            raise RuntimeError("host model library disabled")
    assert not {"torch","numpy","transformers","safetensors"}.intersection(sys.modules)
    sys.addaudithook(audit)
    return launches


def write_cast(path,records):
    header=dict(version=2,width=132,height=36,env=dict(TERM="xterm-256color"),title="Reflex v8 disconnected serial terminal")
    with path.open("w") as f:
        f.write(json.dumps(header)+"\n")
        for r in records:
            text=r["line"]
            if r["direction"]=="human":
                text="> "+text
            f.write(json.dumps([round(r["ns"]/1e9,6),"o",text+"\r\n"])+"\n")


def run(image,out):
    out.mkdir(parents=True,exist_ok=True)
    launches=disconnection_guard(image)
    with Terminal(image) as t:
        first=t.request(INITIAL)
        assert nums(first,"DONE")==[[0,1,1]] and nums(first,"ACTION")[0][3]==5000
        changed=t.request(EDIT)
        assert nums(changed,"PACKET")==[[8,1],[9,11,173],[10]]
        assert nums(changed,"DONE")==[[0,2,2]] and nums(changed,"ACTION")[0][3]==173
        current_age=nums(changed,"FIELDS")[0][6]
        assert 0<current_age<173
        callbacks=[nums([t.wait_event()],"EVENT")[0]]
        for _ in range(2):
            t.request("/event")
            callbacks.extend(nums([t.wait_event()],"EVENT"))
        assert all(r[0]==2 and r[2:8]==[173,1,0,0,-1,2] for r in callbacks)
        independent=t.request("/new "+INDEPENDENT)
        cb=nums([t.wait_event()],"EVENT")[0]
        assert nums(independent,"ACTION")[0][3]==20 and cb[2]==20
        assert nums(independent,"DONE")==[[0,3,3]]
        info=t.request("/inspect")
        transcript=t.transcript
        receipt=dict(image_sha256=hashlib.sha256(image.read_bytes()).hexdigest(),
                     qemu_argv=[Path(t.command[0]).name,*["<boot-image>" if arg==str(image.resolve()) else arg for arg in t.command[1:]]],
                     host_child_launches=launches,host_model_modules_loaded=False,network="none",guest_disks=0,
                     constructor_packets=len(nums(first,"PACKET")),edit=nums(changed,"PACKET"),
                     first_age=5000,previous_job_age_at_edit=current_age,revised_age=173,
                     revision2_callbacks=len(callbacks),revision2_inference_count=2,
                     independent_requested_age=5000,independent_emitted_age=cb[2],
                     guest_memory=nums(info,"MEMORY")[0],transcript=transcript)
    write_cast(out/"standalone.cast",transcript)
    (out/"standalone.json").write_text(json.dumps(receipt,sort_keys=True,indent=2)+"\n")
    print("Disconnected guest: 5000 -> 173 ms, three callbacks at revision 2; independent 'five seconds' ->",cb[2],"ms.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    opts=p.parse_args()
    run(opts.image,opts.out)
