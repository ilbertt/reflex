"""Measure READY and protected page inspection under bounded, serialized QEMU RAM configurations."""
import argparse
import json
from pathlib import Path
import tempfile
import shutil
import time
from .transport import Terminal,FirmwareTerminal
from experiments.native_modality_v11.machine.verify import records

def run(direct,medium,firmware):
    results=[]
    for mode,sizes in (("direct",[512,768]),("uefi",[1536,1792,2048])):
        for size in sizes:
            with tempfile.TemporaryDirectory() as work:
                if mode=="uefi":
                    nvram=Path(work)/"temporary-vars.fd"
                    shutil.copyfile(firmware/"edk2-i386-vars.fd",nvram)
                    guest=FirmwareTerminal(medium,firmware,nvram,boot_timeout=25)
                else:
                    guest=Terminal(direct,timeout=25)
                guest.command[guest.command.index("-m")+1]=f"{size}M"
                start=time.monotonic()
                result={"mode":mode,"ram_mib":size,"reached_ready":False,"verified":False}
                try:
                    with guest:
                        result["reached_ready"]=True
                        rows=guest.request("/inspect")
                        result["boot_ms"]=guest.boot_ns/1e6
                        result["verified"]=records(rows,"PAGES")[0][2:]==[0,1,1,9,9,9,11]
                except (TimeoutError,EOFError,ValueError) as err:
                    result["error"]=str(err)
                result["elapsed_s"]=time.monotonic()-start
                result["last_uart_lines"]=[e["line"] for e in guest.transcript[-3:]]
                results.append(result)
                print(mode,size,result["verified"],flush=True)
    return results

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image",required=True,type=Path);p.add_argument("--medium",required=True,type=Path)
    p.add_argument("--firmware-dir",required=True,type=Path);p.add_argument("--out",required=True,type=Path)
    a=p.parse_args();a.out.write_text(json.dumps(run(a.image,a.medium,a.firmware_dir),indent=2)+"\n")
