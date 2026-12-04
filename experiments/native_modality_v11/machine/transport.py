"""Standard-library serial transport. Human text is the only model input."""
from pathlib import Path
import os
import selectors
import subprocess
import tempfile
import time
from experiments.native_modality_v9.guest.transport import Terminal as BaseTerminal, command as v9_command

def command(image):
    args=v9_command(image)
    if "REFLEX_V11_RAM" in os.environ:
        args[args.index("-m")+1]=os.environ["REFLEX_V11_RAM"]
    return args


class Terminal(BaseTerminal):
    def __init__(self,image,timeout=300):
        super().__init__(image,timeout)
        self.command=command(image)

    def __enter__(self):
        self.errors=tempfile.TemporaryFile()
        self.selector=selectors.DefaultSelector()
        self.start=time.monotonic_ns()
        self.process=subprocess.Popen(self.command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                                      stderr=self.errors,bufsize=0)
        try:
            self.selector.register(self.process.stdout,selectors.EVENT_READ)
            hello=self._line()
            if not hello.startswith("REFLEX11 READY "):
                raise ValueError(hello)
            self.cycles_per_ms=int(hello.split()[2],0)
            self.boot_ns=time.monotonic_ns()-self.start
            return self
        except BaseException:
            self.__exit__(None,None,None)
            raise


class FirmwareTerminal(Terminal):
    def __init__(self,image,firmware,nvram,boot_timeout=90):
        super().__init__(image,timeout=300)
        self.command=[os.environ.get("QEMU","qemu-system-x86_64"),"-machine","q35","-accel","tcg",
                      "-cpu","max","-m",os.environ.get("REFLEX_V11_RAM","2048M"),"-smp","1",
                      "-nodefaults","-nic","none","-display","none","-monitor","none","-no-reboot",
                      "-serial","stdio","-drive",f"if=pflash,format=raw,unit=0,readonly=on,file={firmware}/edk2-x86_64-code.fd",
                      "-drive",f"if=pflash,format=raw,unit=1,file={nvram}","-device","VGA","-device","qemu-xhci",
                      "-drive",f"if=none,id=stick,format=raw,readonly=on,file={image}",
                      "-device","usb-storage,drive=stick,bootindex=1,removable=on"]
        self.boot_timeout=boot_timeout
        self.booting=True
    def _line(self,timeout=None):
        if not self.booting:
            return super()._line(timeout)
        deadline=time.monotonic()+self.boot_timeout
        while time.monotonic()<deadline:
            line=super()._line(max(0,deadline-time.monotonic()))
            if "REFLEX11 READY " in line:
                self.booting=False
                return line[line.index("REFLEX11 READY "):]
        raise TimeoutError("UEFI did not reach guest terminal")
