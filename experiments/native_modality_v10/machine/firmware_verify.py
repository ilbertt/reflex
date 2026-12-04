"""Boot the read-only removable-media file using UEFI and run one freshly learned application."""
import argparse
import json
import os
from pathlib import Path
import selectors
import shutil
import subprocess
import tempfile
import time


def verify(image, firmware, prompt, x, y, expected=None, boot_timeout=90):
    code=firmware/"edk2-x86_64-code.fd"
    nvram=firmware/"edk2-i386-vars.fd"
    with tempfile.TemporaryDirectory() as work:
        writable=Path(work)/"temporary-vars.fd"
        shutil.copyfile(nvram,writable)
        args=[os.environ.get("QEMU","qemu-system-x86_64"),"-machine","q35","-accel","tcg",
              "-cpu","max","-smp","1","-m",os.environ.get("REFLEX_V10_RAM","2048M"),
              "-nodefaults","-nic","none","-display","none","-monitor","none","-serial","stdio","-no-reboot",
              "-drive",f"if=pflash,format=raw,unit=0,readonly=on,file={code}",
              "-drive",f"if=pflash,format=raw,unit=1,file={writable}",
              "-device","VGA","-device","qemu-xhci",
              "-drive",f"if=none,id=stick,format=raw,readonly=on,file={image}",
              "-device","usb-storage,drive=stick,bootindex=1,removable=on"]
        start=time.monotonic()
        proc=subprocess.Popen(args,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,bufsize=0)
        pending=bytearray()
        events=[]
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(proc.stdout,selectors.EVENT_READ)
                def receive(marker,timeout):
                    end=time.monotonic()+timeout
                    while marker not in pending:
                        if not selector.select(max(0,end-time.monotonic())):raise TimeoutError((marker,bytes(pending[-512:])))
                        data=os.read(proc.stdout.fileno(),65536)
                        if not data:raise EOFError(pending[-600:].decode(errors="replace"))
                        pending.extend(data)
                    pos=pending.index(marker)
                    while b"\n" not in pending[pos:]:
                        if not selector.select(max(0,end-time.monotonic())):raise TimeoutError((marker,bytes(pending[-512:])))
                        data=os.read(proc.stdout.fileno(),4096)
                        if not data:raise EOFError(marker)
                        pending.extend(data)
                    endline=pending.index(b"\n",pos)+1
                    text=bytes(pending[:endline]).decode("ascii",errors="backslashreplace")
                    del pending[:endline]
                    events.append(dict(direction="guest",ms=(time.monotonic()-start)*1000,text=text))
                    return text
                def request(text):
                    if "\r" in text or "\n" in text:raise ValueError("one terminal line")
                    events.append(dict(direction="human",ms=(time.monotonic()-start)*1000,text=text))
                    proc.stdin.write(text.encode("ascii")+b"\n")
                    return receive(b"DONE ",300)
                receive(b"REFLEX10 READY ",boot_timeout)
                boot=(time.monotonic()-start)*1000
                inspected=request("/inspect")
                assert "MEMORY 64 9 11 1" in inspected and "STATE 0 0 0 0 0" in inspected
                installed=None
                result=None
                if prompt is not None:
                    request("/mode 1")
                    generated=request(prompt)
                    installed="INSTALL 0 " in generated
                    ran=request(f"/run {x} {y}")
                    result=next((list(map(int,l.split()[1:])) for l in ran.splitlines() if l.startswith("RESULT ")),None)
                    assert result is not None
                    if installed: assert "INFERENCE " in generated and "ROW " in generated
                    else: assert result[0] != 0
        finally:
            proc.terminate()
            try:proc.wait(timeout=5)
            except subprocess.TimeoutExpired:proc.kill();proc.wait()
    return dict(boot_ms=boot,through_result_ms=events[-1]["ms"],firmware_loader="OVMF + Limine",
                physical_hardware=False,media=image.name,boot_image_read_only=True,qemu_direct_kernel=False,
                installed=installed,result=result,expected=expected,
                semantic_exact=None if expected is None else bool(installed and result[0]==0 and result[3]==expected),transcript=events)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image",type=Path,required=True)
    p.add_argument("--firmware-dir",type=Path,required=True)
    p.add_argument("--prompt",required=True)
    p.add_argument("--x",type=int,default=5);p.add_argument("--y",type=int,default=3)
    p.add_argument("--boot-timeout",type=float,default=90)
    p.add_argument("--expected",type=int,help="Offline verdict, never transmitted to the guest")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();record=verify(a.image,a.firmware_dir,a.prompt,a.x,a.y,a.expected,a.boot_timeout)
    a.out.write_text(json.dumps(record,indent=2,sort_keys=True)+"\n")
    print("UEFI boot",record["boot_ms"],"ms; fresh proposal installed",record["installed"],"result",record["result"])
