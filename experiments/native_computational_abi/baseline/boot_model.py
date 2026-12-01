"""Bounded boot/generation probe for the released Q8 NVDIMM and unchanged OS."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import select
import subprocess
import time

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--elf',type=Path,required=True)
    parser.add_argument('--weights',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--accel',choices=('tcg','kvm'),default='tcg')
    parser.add_argument('--seconds',type=int,default=90)
    args=parser.parse_args()
    for path, digest in [(args.weights,'26aa8cdfbf9337be7cd187ce3044d05b6a0346519ef0736496c5062111dd6511'),
                         (args.elf,'c400e3a87bf6e9f4f5a6b4889b6533f47c6b3790fd999f8ac246bba0cf09731f')]:
        with path.open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=digest:
                raise ValueError(f'pinned digest mismatch for {path.name}')
    cmd=['qemu-system-x86_64','-no-user-config','-nic','none','-monitor','none','-no-reboot',
         '-display','none','-vga','std','-serial','stdio','-accel',args.accel,
         '-cpu','max' if args.accel=='tcg' else 'host','-machine','pc,nvdimm=on',
         '-m','3G,slots=2,maxmem=8G','-smp','2','-kernel',str(args.elf),
         '-object',f'memory-backend-file,id=zmodel,mem-path={args.weights.resolve()},size={args.weights.stat().st_size},readonly=on',
         '-device','nvdimm,id=nv1,memdev=zmodel,unarmed=on']
    text=bytearray()
    sent=False
    start=time.monotonic()
    with subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,bufsize=0) as vm:
        try:
            while time.monotonic()-start<args.seconds and len(text)<500_000:
                if select.select([vm.stdout],[],[],0.2)[0]:
                    b=os.read(vm.stdout.fileno(),8192)
                    if not b:
                        break
                    text.extend(b)
                if not sent and b'zero-app> ' in text:
                    vm.stdin.write(b'gentest arkanoid\n')
                    sent=True
                if b'[STAGE3_GEN] PASS' in text or b'[STAGE3_GEN] FAIL' in text:
                    break
        finally:
            pre_stop=vm.poll()
            if pre_stop is None:
                vm.kill()
            vm.wait()
    log=text.decode(errors='replace')
    args.out.write_text(json.dumps(dict(accelerator=args.accel,seconds=time.monotonic()-start,
        deadline_s=args.seconds,guest_prompt=sent,model_ready=' ready (' in log,command='gentest arkanoid',
        passed='[STAGE3_GEN] PASS' in log,exit_before_cleanup=pre_stop,serial=log[-32000:]),indent=2)+'\n')
if __name__=='__main__':
    main()
