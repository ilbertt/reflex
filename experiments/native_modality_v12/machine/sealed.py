"""Fixed serial inputs and read-only receipt checks. The host supplies no synthesis or labels at runtime."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import shutil
from .transport import Terminal,FirmwareTerminal

DEFAULT=Path(__file__).with_name("sealed-notebook.json")

def apply(guest,script):
    steps=json.loads(script.read_text())["steps"]
    for i,step in enumerate(steps):
        if "wait" in step:
            actual=guest._line(10)
            if actual!=step["wait"]:raise AssertionError((i,step,actual))
            continue
        rows=guest.request(step["send"])
        for expected in step["expect"]:
            if expected not in rows:raise AssertionError((i,step["send"],expected,rows[-15:]))
    return len(steps)

def run(image,out,script=DEFAULT,firmware=None):
    with tempfile.TemporaryDirectory() as work:
        if firmware:
            nv=Path(work)/"temporary-vars.fd";shutil.copyfile(firmware/"edk2-i386-vars.fd",nv)
            guest=FirmwareTerminal(image.resolve(),firmware.resolve(),nv)
        else:guest=Terminal(image)
        with guest:
            evidence={"completed":False,"physical_hardware":False,"firmware":bool(firmware),
                      "script_sha256":hashlib.sha256(script.read_bytes()).hexdigest(),"command":guest.command,
                      "cycles_per_ms":guest.cycles_per_ms,"boot_ns":guest.boot_ns}
            try:
                evidence["steps"]=apply(guest,script);evidence["completed"]=True
            finally:
                evidence["transcript"]=guest.transcript
                evidence["reuse"]=[e["line"] for e in guest.transcript if e["line"].startswith("REUSE ")]
                with image.open("rb") as f:evidence["image_sha256"]=hashlib.file_digest(f,"sha256").hexdigest()
                out.write_text(json.dumps(evidence,indent=2)+"\n")
    print("Fixed v12 notebook serial script passed",evidence["steps"],"steps",flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--image",required=True,type=Path);p.add_argument("--out",required=True,type=Path)
    p.add_argument("--script",default=DEFAULT,type=Path);p.add_argument("--firmware-dir",type=Path)
    a=p.parse_args();run(a.image,a.out,a.script,a.firmware_dir)
