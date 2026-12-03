"""Host side of the fixed-size v7 guest binary transport."""
from collections import deque
import os
from pathlib import Path
import selectors
import shutil
import struct
import subprocess
import tempfile
import time

FRAME = struct.Struct("<32i")
MAGIC = 0x37584652
STEP, DECIDE, ARM, CANCEL, INSPECT, PROBE, HELLO, TIMER_RESULT, OPEN_V7, OBSERVE = range(1, 11)
HERE = Path(__file__).resolve().parent


def build(out_dir):
    """Build the freestanding multiboot guest using Clang and LLVM lld."""
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    compiler = os.environ.get("CLANG", "clang")
    linker = os.environ.get("LD_LLD", "ld.lld")
    flags = ["--target=i386-unknown-none", "-march=i686", "-mno-sse", "-mno-mmx",
             "-msoft-float", "-Oz", "-ffreestanding", "-fno-builtin",
             "-fno-pic", "-fno-stack-protector", "-fno-asynchronous-unwind-tables",
             "-Wall", "-Wextra", "-Werror"]
    objects = []
    for source in ("boot.S", "kernel.c", "memory.c", "policy.c"):
        obj = out_dir / (Path(source).stem + ".o")
        subprocess.run([compiler, *flags, "-c", HERE / source, "-o", obj], check=True)
        objects.append(obj)
    image = out_dir / "reflex-v7.elf"
    subprocess.run([linker, "-m", "elf_i386", "--build-id=none", "-T",
                    HERE / "guest.ld", "-o", image, *objects], check=True)
    return image


class Guest:
    """One bounded guest, one controller and one multiplexed binary UART."""
    def __init__(self, image, *, timeout=10, abi=6):
        if abi not in (6, 7):
            raise ValueError("expected ABI 6 or 7")
        self.abi = abi
        self.image = Path(image)
        self.timeout = timeout
        self.seq = 0
        self.events = deque()
        self.process = None

    def __enter__(self):
        qemu = os.environ.get("QEMU") or shutil.which("qemu-system-x86_64") or "qemu-system-i386"
        self.errors = tempfile.TemporaryFile()
        try:
            self.process = subprocess.Popen(
                [qemu, "-machine", "pc", "-accel", "tcg", "-cpu", "max", "-smp", "1",
                 "-m", "16M", "-kernel", self.image, "-nic", "none", "-no-reboot",
                 "-nodefaults", "-display", "none", "-monitor", "none", "-serial", "stdio"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.errors, bufsize=0)
            if self._read() != (HELLO, 0, (1, 32)):
                raise ValueError("unexpected guest hello")
            if self.abi == 7 and self.command(OPEN_V7) != (0,):
                raise ValueError("guest refused the lifecycle device")
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, *_):
        if self.process is not None:
            self.process.terminate()
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=3)
            self.process.stdout.close()
            self.process.stdin.close()
        self.errors.close()

    def _read(self, timeout=None):
        data = bytearray()
        deadline = time.monotonic() + (self.timeout if timeout is None else timeout)
        with selectors.DefaultSelector() as selector:
            selector.register(self.process.stdout, selectors.EVENT_READ)
            while len(data) < FRAME.size:
                if not selector.select(max(0, deadline - time.monotonic())):
                    raise TimeoutError("guest UART did not return a complete frame")
                chunk = os.read(self.process.stdout.fileno(), FRAME.size-len(data))
                if not chunk:
                    self.errors.seek(0)
                    raise RuntimeError("guest exited: " + self.errors.read().decode(errors="replace"))
                data.extend(chunk)
        magic, op, seq, n, *payload = FRAME.unpack(data)
        if magic != MAGIC or not 0 <= n <= 28:
            raise ValueError("invalid guest frame")
        return op, seq, tuple(payload[:n])

    def command(self, op, values=()):
        values = tuple(values)
        if len(values) > 28 or not all(isinstance(v, int) and not isinstance(v, bool) for v in values):
            raise ValueError("expected at most 28 signed integer words")
        self.seq += 1
        self.process.stdin.write(FRAME.pack(MAGIC, op, self.seq, len(values), *values, *([0]*(28-len(values)))))
        while True:
            kind, sequence, result = self._read()
            if kind == TIMER_RESULT:
                self.events.append((sequence, result))
            elif (kind, sequence) == (op, self.seq):
                return result
            else:
                raise ValueError("unexpected guest response")

    def step(self, packet):
        return self.command(STEP, packet)

    def decide(self, fields):
        reply = self.command(DECIDE, fields)
        status = reply[0]
        if status:
            raise ValueError("invalid decision")
        eligible, rank, retry, *wake = reply[1:]
        return (bool(eligible), rank, bool(retry), *wake)

    def observe(self, fields):
        """Invoke a v7 graph and register its requested absolute wake age if deferred."""
        result = self.command(OBSERVE, fields)
        if result[0]:
            raise ValueError(f"observation rejected: {result}")
        _, eligible, rank, retry, wake, handle = result
        return bool(eligible), rank, bool(retry), wake, handle

    def arm(self, milliseconds, fields):
        """Arm a one-shot PIT timer; its handle is the request sequence."""
        result = self.command(ARM, (milliseconds, *fields))
        if result != (0,):
            raise ValueError(f"timer rejected: {result}")
        return self.seq

    def cancel(self, handle):
        return self.command(CANCEL, (handle,))

    def wait_event(self, timeout=None):
        """Return (arm handle, event observation), including v7 wake age and updated age."""
        if self.events:
            return self.events.popleft()
        kind, seq, result = self._read(timeout)
        if kind != TIMER_RESULT:
            raise ValueError("expected hardware event")
        return seq, result

    def inspect(self):
        names = ("paging", "write_protect", "pae", "nx", "code_flags", "data_flags",
                 "text_flags", "private_flags", "last_ring", "evaluations", "timer_events",
                 "idle_halts", "generated_bytes", "linked_span_bytes", "trusted_text_bytes",
                 "writable_executable_pages", "uart_overruns")
        return dict(zip(names, self.command(INSPECT), strict=True))

    def probe(self):
        return self.command(PROBE)
