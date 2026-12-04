"""Replay a fixed human input transcript. Fail on any changed question or application result."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import shutil
from .transport import FirmwareTerminal, Terminal

def run(image,out,firmware=None,script=Path(__file__).with_name("sealed.json")):
    steps=json.loads(script.read_text())["steps"]
    with tempfile.TemporaryDirectory() as work:
        if firmware:
            vars_file=Path(work)/"temporary-vars.fd"
            shutil.copyfile(firmware/"edk2-i386-vars.fd",vars_file)
            guest=FirmwareTerminal(image.resolve(),firmware.resolve(),vars_file)
        else:
            guest=Terminal(image)
        with guest:
            evidence={"completed":False,"physical_hardware":False,"firmware":bool(firmware),
                      "script_sha256":hashlib.sha256(script.read_bytes()).hexdigest(),"steps":len(steps),
                      "command":guest.command,"boot_ns":guest.boot_ns,"cycles_per_ms":guest.cycles_per_ms}
            try:
                for step in steps:
                    if "wait" in step:
                        actual=guest.wait_event(10)
                        if actual!=step["wait"]:
                            raise AssertionError((step,actual))
                        continue
                    rows=guest.request(step["send"])
                    if not rows[-1].startswith("DONE 0 "):
                        raise AssertionError((step,rows[-1]))
                    for prefix in step["expect"]:
                        if not any(row.startswith(prefix) for row in rows):
                            raise AssertionError((step,prefix,rows[-6:]))
                    for prefix in step.get("forbid",[]):
                        if any(row.startswith(prefix) for row in rows):
                            raise AssertionError((step,prefix))
                evidence["completed"]=True
            finally:
                evidence["transcript"]=guest.transcript
                evidence["reuse"]=[e["line"] for e in guest.transcript if e["line"].startswith("REUSE ")]
                with image.open("rb") as f:evidence["image_sha256"]=hashlib.file_digest(f,"sha256").hexdigest()
                out.write_text(json.dumps(evidence,indent=2)+"\n")
    print("Fixed-input UART replay passed",len(steps),"steps; boot ms",evidence["boot_ns"]/1e6)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image",required=True,type=Path)
    p.add_argument("--firmware-dir",type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--script",type=Path,default=Path(__file__).with_name("sealed.json"))
    a=p.parse_args();run(a.image,a.out,a.firmware_dir,a.script)
