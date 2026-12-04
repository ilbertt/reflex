"""Standard-library serial transport. Human text is the only model input."""
from pathlib import Path
import selectors
import subprocess
import tempfile
import time
from experiments.native_modality_v9.guest.transport import Terminal as BaseTerminal, command

class Terminal(BaseTerminal):
    def __enter__(self):
        self.errors=tempfile.TemporaryFile()
        self.selector=selectors.DefaultSelector()
        self.start=time.monotonic_ns()
        self.process=subprocess.Popen(self.command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                                      stderr=self.errors,bufsize=0)
        try:
            self.selector.register(self.process.stdout,selectors.EVENT_READ)
            hello=self._line()
            if not hello.startswith("REFLEX10 READY "):
                raise ValueError(hello)
            self.cycles_per_ms=int(hello.split()[2],0)
            self.boot_ns=time.monotonic_ns()-self.start
            return self
        except BaseException:
            self.__exit__(None,None,None)
            raise
