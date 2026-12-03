"""Boot the read-only GPT image through real OVMF firmware and inspect the protected CPU."""
import argparse
import json
import os
from pathlib import Path
import selectors
import shutil
import subprocess
import tempfile
import time

def verify(image,firmware,prompt=None):
    code=firmware/"edk2-x86_64-code.fd"
    nvram=firmware/"edk2-i386-vars.fd"
    with tempfile.TemporaryDirectory() as d:
        vars_file=Path(d)/"ephemeral-vars.fd"
        shutil.copyfile(nvram,vars_file)
        argv=[os.environ.get("QEMU","qemu-system-x86_64"),"-machine","q35","-accel","tcg","-cpu","max",
              "-smp","1","-m",os.environ.get("REFLEX_V9_RAM","2048M"),"-nodefaults","-nic","none",
              "-display","none","-monitor","none","-serial","stdio","-no-reboot",
              "-drive",f"if=pflash,format=raw,readonly=on,unit=0,file={code}",
              "-drive",f"if=pflash,format=raw,unit=1,file={vars_file}",
              "-device","VGA","-device","qemu-xhci","-drive",f"if=none,id=stick,format=raw,readonly=on,file={image}",
              "-device","usb-storage,drive=stick,bootindex=1,removable=on"]
        start=time.monotonic()
        proc=subprocess.Popen(argv,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,bufsize=0)
        data=bytearray()
        sent=False
        completed=False
        inspected=False
        boot_ms=None
        try:
            with selectors.DefaultSelector() as sel:
                sel.register(proc.stdout,selectors.EVENT_READ)
                while time.monotonic()-start<180:
                    if not sel.select(1):continue
                    chunk=os.read(proc.stdout.fileno(),65536)
                    if not chunk:break
                    data.extend(chunk)
                    if not sent and b"REFLEX9 READY " in data:
                        proc.stdin.write(b"/inspect\n")
                        sent=True
                    if sent and not inspected and b"DONE 0 0 0" in data:
                        inspected=True
                        boot_ms=(time.monotonic()-start)*1000
                        if not prompt:completed=True;break
                        proc.stdin.write(("/one "+prompt+"\n").encode("ascii"))
                    if inspected and prompt and b"INFERENCE 0 " in data and data.splitlines()[-1].startswith(b"DONE ") and data.splitlines()[-1].endswith(b" 1"):
                        completed=True
                        break
            transcript=data.decode("ascii",errors="backslashreplace")
            if not completed or not inspected or "MEMORY 64 9 11 1" not in transcript or (prompt and "INFERENCE 0 " not in transcript):
                raise RuntimeError("firmware boot failed: "+repr(transcript[-3500:]))
        finally:
            proc.terminate()
            try:proc.wait(timeout=5)
            except subprocess.TimeoutExpired:proc.kill();proc.wait()
        normalized=[str(x).replace(str(image),"<media>").replace(str(firmware),"<firmware>").replace(str(vars_file),"<temporary-vars>") for x in argv]
        return dict(image=image.name,boot_to_inspection_ms=boot_ms,through_final_response_ms=(time.monotonic()-start)*1000,argv=normalized,prompt=prompt,
                    boot_via_uefi=True,physical_hardware=False,transcript=transcript)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image",type=Path,required=True)
    p.add_argument("--firmware-dir",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--prompt",help="Optional ordinary human request to infer after boot")
    a=p.parse_args()
    result=verify(a.image,a.firmware_dir,a.prompt)
    a.out.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
    print("OVMF loaded the removable read-only image, entered long mode and responded on serial.")
