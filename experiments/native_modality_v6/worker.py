"""Capability-scoped real child processes with a finite numerical byte-buffer instruction set."""
from __future__ import annotations

import atexit
import ctypes
from dataclasses import dataclass
import os
from pathlib import Path
import secrets
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time

SAMPLE, XOR, FNV64, AFFINE = range(1, 5)
RUNNING, PAUSED, SUCCEEDED, FAILED, CANCELLED, LIMITED = range(1, 7)
OK, INVALID, FUEL, OUTPUT, ISOLATION, IO, CPU, WALL, MEMORY, USER_CANCEL, EXIT = range(11)
MAX_BYTES = 1 << 20
MAX_RECORDS = 256
HEADER = struct.Struct("<8I")
REPLY = struct.Struct("<4I4Q")
IN_MAGIC, OUT_MAGIC = 0x36574652, 0x36524f57
ARITY = {SAMPLE: 4, XOR: 2, FNV64: 2, AFFINE: 3}
_BUILD_LOCK = threading.Lock()
_BINARY = None


def integer(value, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"value must be an integer in [{low}, {high}]")
    return value


@dataclass(frozen=True)
class Limits:
    cpu_ms: int = 1000
    wall_ms: int = 5000
    memory_bytes: int = 128 << 20
    output_bytes: int = MAX_BYTES

    def __post_init__(self):
        integer(self.cpu_ms, 1, 10000)
        integer(self.wall_ms, 1, 60000)
        integer(self.memory_bytes, 1 << 20, 512 << 20)
        integer(self.output_bytes, 0, MAX_BYTES)


@dataclass(frozen=True)
class Sample:
    state: int
    cpu_ns: int
    wall_ns: int
    rss_bytes: int
    peak_rss_bytes: int
    reason: int = OK
    output: bytes = b""
    child_cpu_ns: int = 0
    child_peak_rss_bytes: int = 0
    child_elapsed_ns: int = 0
    child_uid: int = -1
    filter_enabled: bool = False
    wait4_peak_rss_bytes: int = 0
    child_image_peak_rss_bytes: int = 0


def prepare():
    """Compile the tracked, fixed interpreter once into an owner-only writable directory."""
    global _BINARY
    with _BUILD_LOCK:
        if _BINARY is not None:
            return _BINARY
        directory = Path(tempfile.mkdtemp(prefix="reflex-worker-"))
        os.chmod(directory, 0o711)  # A uid-dropped child may traverse to the executable.
        path = directory / "worker"
        command = ["cc", "-O2", "-std=c11", "-Wall", "-Wextra", "-Werror"]
        if sys.platform == "darwin":
            command += ["-Wno-deprecated-declarations", "-lsandbox"]
            sdk = Path("/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk")
            if sdk.is_dir():
                command += ["-isysroot", str(sdk)]
        try:
            subprocess.run([*command, str(Path(__file__).with_suffix(".c")), "-o", str(path)], check=True)
            os.chmod(path, 0o555)
        except BaseException:
            shutil.rmtree(directory)
            raise
        atexit.register(shutil.rmtree, directory, ignore_errors=True)
        _BINARY = path
        return path


def _wire(program, payload, limits):
    if type(payload) is not bytes or len(payload) > MAX_BYTES or type(limits) is not Limits:
        raise ValueError("invalid input buffer or limits")
    if type(program) not in (tuple, list) or not 1 <= len(program) <= 16:
        raise ValueError("expected one to sixteen instructions")
    wire = bytearray(HEADER.pack(IN_MAGIC, len(program), len(payload), limits.cpu_ms,
                                 limits.wall_ms, limits.memory_bytes, limits.output_bytes, 0))
    for row in program:
        if type(row) not in (tuple, list) or not row:
            raise ValueError("invalid numerical instruction")
        op = integer(row[0], SAMPLE, AFFINE)
        if len(row) != ARITY[op]:
            raise ValueError("invalid instruction width")
        fields = [integer(v, 0, MAX_BYTES) for v in row]
        wire += struct.pack("<4I", *(fields + [0] * (4-len(fields))))
    return wire + payload


if sys.platform == "darwin":
    _LIBPROC = ctypes.CDLL("/usr/lib/libproc.dylib")
    _PROC_INFO = _LIBPROC.proc_pidinfo
    _PROC_INFO.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_int]
    _PROC_INFO.restype = ctypes.c_int
    _TIMEBASE = (ctypes.c_uint32 * 2)()
    if ctypes.CDLL(None).mach_timebase_info(ctypes.byref(_TIMEBASE)) != 0:
        raise OSError("mach_timebase_info failed")
else:
    _HZ = os.sysconf("SC_CLK_TCK")
    _PAGE = os.sysconf("SC_PAGE_SIZE")


def _live(pid):
    """Observe only a still-owned unreaped child. Return cumulative CPU ns and current RSS."""
    if sys.platform == "darwin":
        data = ctypes.create_string_buffer(96)
        if _PROC_INFO(pid, 4, 0, data, len(data)) != len(data):
            return 0, 0, 0
        _, rss, user, system = struct.unpack_from("=4Q", data)
        return (user + system) * _TIMEBASE[0] // _TIMEBASE[1], rss, rss
    base=Path(f"/proc/{pid}")
    try:
        # status VmRSS/statm agree with ps on the measured host. stat's faster
        # RSS counter can lag by hundreds of KiB even for an OS-stopped task.
        fields={}
        for line in (base/"status").read_text().splitlines():
            if line.startswith(("VmRSS:","VmHWM:")):
                key, value, unit=line.split()
                if unit!="kB":raise ValueError("unexpected procfs memory unit")
                fields[key]=int(value)*1024
        try:
            cpu=int((base/"schedstat").read_text().split()[0])
        except (FileNotFoundError,PermissionError):
            stat=(base/"stat").read_text().rsplit(")",1)[1].split()
            cpu=(int(stat[11])+int(stat[12]))*10**9//_HZ
        return cpu,fields.get("VmRSS:",0),fields.get("VmHWM:",0)
    except (FileNotFoundError,ProcessLookupError,PermissionError):
        return 0,0,0


@dataclass
class _Job:
    child: subprocess.Popen
    result: object
    started: int
    limits: Limits
    sample: Sample
    requested_reason: int = OK


class WorkerSupervisor:
    """One trusted owner of a bounded set of unprivileged, direct child processes."""
    def __init__(self, max_workers=1):
        self.max_workers = integer(max_workers, 1, 4)
        self._binary = prepare()
        self._jobs = {}
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._monitor, daemon=True, name="reflex-worker-watchdog")
        self._thread.start()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def start(self, program, payload: bytes, limits=Limits()):
        data = _wire(program, payload, limits)
        with self._lock:
            if self._stop.is_set():
                raise RuntimeError("closed worker supervisor")
            for j in self._jobs.values():
                if j.sample.state in (RUNNING, PAUSED):
                    self._advance(j)
            if sum(j.sample.state in (RUNNING, PAUSED) for j in self._jobs.values()) >= self.max_workers:
                raise RuntimeError("worker slots full")
            if len(self._jobs) >= MAX_RECORDS:
                raise RuntimeError("worker receipt slots full")
            output = tempfile.TemporaryFile()
            try:
                with tempfile.TemporaryFile() as inp:
                    inp.write(data); inp.seek(0)
                    identity = dict(user=65534, group=65534, extra_groups=()) if os.geteuid() == 0 else {}
                    tic = time.monotonic_ns()
                    child = subprocess.Popen([str(self._binary)], stdin=inp, stdout=output,
                        stderr=subprocess.DEVNULL, env={"LC_ALL":"C"}, cwd="/", close_fds=True,
                        restore_signals=True, process_group=0, **identity)
            except BaseException:
                output.close()
                raise
            handle = secrets.randbits(62) + 1
            while handle in self._jobs:
                handle = secrets.randbits(62) + 1
            self._jobs[handle] = _Job(child, output, tic, limits, Sample(RUNNING,0,0,0,0))
            return handle

    def _lookup(self, handle):
        if type(handle) is not int or handle not in self._jobs:
            raise KeyError("unknown worker capability")
        return self._jobs[handle]

    def _finish(self, j, status, usage):
        code = os.waitstatus_to_exitcode(status)
        j.child.returncode = code  # wait4 collected both the PID and its final per-process usage.
        cpu = round((usage.ru_utime+usage.ru_stime)*10**9)
        life_peak = int(usage.ru_maxrss)*(1 if sys.platform=="darwin" else 1024)
        peak = max(j.sample.peak_rss_bytes,life_peak) if sys.platform=="darwin" else j.sample.peak_rss_bytes
        elapsed = time.monotonic_ns()-j.started
        reason = j.requested_reason
        output = b""
        child_cpu = child_peak = child_time = image_peak = 0
        uid = -1
        protected = False
        with j.result as result:
            if reason == OK:
                reason = {-signal.SIGPROF:CPU, -signal.SIGXCPU:CPU, -signal.SIGALRM:WALL,
                          -signal.SIGXFSZ:OUTPUT, 31:INVALID,32:FUEL,33:OUTPUT,34:ISOLATION,35:IO,
                          0:OK}.get(code, EXIT)
            if reason == OK:
                result.seek(0)
                data = result.read(REPLY.size+j.limits.output_bytes+1)
                if len(data)<REPLY.size:
                    reason = IO
                else:
                    magic,n,uid,flags,child_cpu,child_peak,child_time,image_peak = REPLY.unpack_from(data)
                    peak=max(peak,image_peak)
                    protected = flags == 1
                    if magic!=OUT_MAGIC or n!=len(data)-REPLY.size or n>j.limits.output_bytes or uid==0 or not protected:
                        reason = IO
                    elif peak>j.limits.memory_bytes:
                        reason = MEMORY
                    elif cpu>j.limits.cpu_ms*10**6:
                        reason = CPU
                    elif elapsed>j.limits.wall_ms*10**6:
                        reason = WALL
                    else:
                        output = data[REPLY.size:]
        state = SUCCEEDED if reason==OK else CANCELLED if reason==USER_CANCEL else (
            LIMITED if reason in (CPU, WALL, MEMORY, FUEL, OUTPUT) else FAILED)
        j.sample = Sample(state,cpu,elapsed,0,peak,reason,output,child_cpu,child_peak,child_time,uid,protected,life_peak,image_peak)

    def _advance(self, j):
        if j.sample.state not in (RUNNING, PAUSED):
            return
        pid,status,usage = os.wait4(j.child.pid, os.WNOHANG)
        if pid:
            self._finish(j,status,usage)
            return
        now = time.monotonic_ns()-j.started
        cpu,rss,hwm = _live(j.child.pid)
        j.sample = Sample(j.sample.state,max(cpu,j.sample.cpu_ns),now,rss,max(hwm,rss,j.sample.peak_rss_bytes))
        if not j.requested_reason:
            reason = WALL if now>j.limits.wall_ms*10**6 else MEMORY if rss>j.limits.memory_bytes else OK
            if reason:
                j.requested_reason=reason
                os.kill(j.child.pid,signal.SIGKILL)

    def _monitor(self):
        while not self._stop.wait(.002):
            with self._lock:
                for j in self._jobs.values():
                    self._advance(j)

    def poll(self, handle):
        with self._lock:
            j=self._lookup(handle)
            self._advance(j)
            return j.sample

    def wait(self, handle, timeout=None):
        end=None if timeout is None else time.monotonic()+timeout
        while True:
            sample=self.poll(handle)
            if sample.state not in (RUNNING,PAUSED):
                return sample
            if end is not None and time.monotonic()>=end:
                raise TimeoutError("worker still active")
            time.sleep(.001)

    def pause(self, handle):
        with self._lock:
            j=self._lookup(handle);self._advance(j)
            if j.sample.state==RUNNING and not j.requested_reason:
                os.kill(j.child.pid,signal.SIGSTOP)
                _,status,usage=os.wait4(j.child.pid,os.WUNTRACED)
                if os.WIFSTOPPED(status):
                    cpu,rss,hwm=_live(j.child.pid)
                    j.sample=Sample(PAUSED,max(cpu,j.sample.cpu_ns),time.monotonic_ns()-j.started,
                                    rss,max(hwm,rss,j.sample.peak_rss_bytes))
                else:self._finish(j,status,usage)
            return j.sample

    def resume(self, handle):
        with self._lock:
            j=self._lookup(handle);self._advance(j)
            if j.sample.state==PAUSED and not j.requested_reason:
                os.kill(j.child.pid,signal.SIGCONT)
                s=j.sample
                j.sample=Sample(RUNNING,s.cpu_ns,s.wall_ns,s.rss_bytes,s.peak_rss_bytes)
            return j.sample

    def cancel(self, handle):
        with self._lock:
            j=self._lookup(handle);self._advance(j)
            if j.sample.state in (RUNNING,PAUSED):
                if not j.requested_reason:
                    j.requested_reason=USER_CANCEL
                os.kill(j.child.pid,signal.SIGKILL)
                _,status,usage=os.wait4(j.child.pid,0)
                self._finish(j,status,usage)
            return j.sample

    def forget(self,handle):
        with self._lock:
            if self.poll(handle).state in (RUNNING,PAUSED):
                raise RuntimeError("active worker")
            del self._jobs[handle]

    def close(self):
        with self._lock:
            self._stop.set()
            for h in list(self._jobs):
                self.cancel(h)
        self._thread.join()
