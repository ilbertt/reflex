"""Line transport for the terminal. Uses only Python's standard library and QEMU."""
import collections
import os
from pathlib import Path
import selectors
import shutil
import struct
import subprocess
import tempfile
import time


def command(image):
    return [os.environ.get("QEMU") or shutil.which("qemu-system-x86_64") or "qemu-system-x86_64",
            "-machine","pc","-accel","tcg","-cpu","max","-smp","1","-m",os.environ.get("REFLEX_V9_RAM","2048M"),
            "-kernel",str(Path(image).resolve()),"-nic","none","-nodefaults","-display","none",
            "-monitor","none","-no-reboot","-serial","stdio"]


class Terminal:
    def __init__(self,image,timeout=300):
        self.command=command(image)
        self.timeout=timeout
        self.pending=bytearray()
        self.events=collections.deque()
        self.transcript=[]
        self.boot_ns=None

    def __enter__(self):
        self.errors=tempfile.TemporaryFile()
        self.selector=selectors.DefaultSelector()
        self.start=time.monotonic_ns()
        self.process=subprocess.Popen(self.command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                                      stderr=self.errors,bufsize=0)
        try:
            self.selector.register(self.process.stdout,selectors.EVENT_READ)
            hello=self._line()
            if not hello.startswith("REFLEX9 READY "):
                raise ValueError(hello)
            self.cycles_per_ms=int(hello.split()[2],0)
            self.boot_ns=time.monotonic_ns()-self.start
            return self
        except BaseException:
            self.__exit__(None,None,None)
            raise

    def __exit__(self,*_):
        self.process.terminate()
        try:
            self.process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=3)
        self.process.stdin.close()
        self.process.stdout.close()
        self.selector.close()
        self.errors.close()

    def _line(self,timeout=None):
        deadline=time.monotonic()+(self.timeout if timeout is None else timeout)
        while b"\n" not in self.pending:
            if not self.selector.select(max(0,deadline-time.monotonic())):
                raise TimeoutError("guest terminal did not return a line")
            chunk=os.read(self.process.stdout.fileno(),65536)
            if not chunk:
                self.errors.seek(0)
                raise EOFError(self.errors.read().decode(errors="replace"))
            self.pending.extend(chunk)
        raw,_,self.pending=self.pending.partition(b"\n")
        line=raw.decode("ascii").rstrip("\r")
        self.transcript.append(dict(direction="guest",ns=time.monotonic_ns()-self.start,line=line))
        return line

    def request(self,text):
        if "\n" in text or "\r" in text:
            raise ValueError("one terminal line per request")
        self.transcript.append(dict(direction="human",ns=time.monotonic_ns()-self.start,line=text))
        self.process.stdin.write(text.encode("ascii")+b"\n")
        lines=[]
        while True:
            line=self._line()
            if line.startswith("EVENT "):
                self.events.append(line)
            else:
                lines.append(line)
                if line.startswith("DONE "):
                    return lines

    def wait_event(self,timeout=None):
        if self.events:
            return self.events.popleft()
        line=self._line(timeout)
        if not line.startswith("EVENT "):
            raise ValueError(line)
        return line

    def stage(self,index):
        rows=self.request(f"/stage {index}")
        parts=rows[0].split()
        assert parts[:2]==["STAGE",str(index)] and int(parts[2])==len(parts)-3
        return [struct.unpack("<f",struct.pack("<I",int(n)))[0] for n in parts[3:]]
