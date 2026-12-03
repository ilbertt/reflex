"""Capabilities for sleeping v6 workers, blocking notifications and monotonic one-shot timers."""
from collections import deque
from enum import IntEnum
import os
import selectors
import signal
import socket
import subprocess
import tempfile
import threading
import time

from experiments.native_modality_v6 import worker as w

NS = 1_000_000
clock = time.monotonic_ns

class Control(IntEnum):
    CLOCK, WAIT, ARM, DISARM, INSPECT, CANCEL, POLICY, SLEEP, WAKE = range(16, 25)

class Mailbox:
    """Bounded messages, one level-triggered readiness byte for a nonempty queue."""
    def __init__(self):
        self.read, self.write = socket.socketpair()
        self.read.setblocking(False)
        self.write.setblocking(False)
        self.queue = deque()
        self.lock = threading.Lock()
        self.selector = selectors.DefaultSelector()
        self.selector.register(self.read, selectors.EVENT_READ)

    def send(self, kind, data=None):
        with self.lock:
            if len(self.queue) >= 512:
                raise BufferError("event queue quota")
            empty = not self.queue
            self.queue.append((kind, data, clock()))
            if empty:
                self.write.send(b"\x01")

    def wait(self, until):
        timeout = None if until is None else max(0, (until - clock()) / 1e9)
        return bool(self.selector.select(timeout))

    def drain(self):
        with self.lock:
            if not self.queue:
                return []
            self.read.recv(1)
            events = list(self.queue)
            self.queue.clear()
            return events

    def close(self):
        self.selector.close()
        self.read.close()
        self.write.close()

class Timers:
    """Expiry carries a revision and a monotonically increasing opaque local generation."""
    def __init__(self):
        self.active = {}
        self.sequence = 0

    def arm(self, job, revision, target):
        old = self.active.get(job)
        if old is not None and old[:2] == (target, revision):
            return old
        if len(self.active) >= 64 and job not in self.active:
            raise BufferError("timer quota")
        self.sequence += 1
        self.active[job] = target, revision, self.sequence
        return self.active[job]

    def disarm(self, job):
        return self.active.pop(job, None)

    def nearest(self):
        return min((v[0] for v in self.active.values()), default=None)

    def due(self, now):
        return sorted((value, job) for job, value in self.active.items() if value[0] <= now)

    def consume(self, job, token, revision):
        if self.active.get(job) != token or token[1] != revision:
            return False
        self.disarm(job)
        return True

class Slot:
    """The idle entity is a real one-shot executable blocked in read(0), with no idle watchdog."""
    def __init__(self, number, mailbox):
        self.number = number
        self.mailbox = mailbox
        self.binary = w.prepare()
        self.lock = threading.Lock()
        self.job = None
        self.thread = None
        self.child = None
        self.result = None
        self._spawn()

    def _spawn(self):
        self.result = tempfile.TemporaryFile()
        identity = dict(user=65534, group=65534, extra_groups=()) if os.geteuid() == 0 else {}
        try:
            self.child = subprocess.Popen([str(self.binary)], stdin=subprocess.PIPE, stdout=self.result,
                         stderr=subprocess.DEVNULL, env={"LC_ALL":"C"}, cwd="/", close_fds=True,
                         restore_signals=True, process_group=0, **identity)
        except BaseException:
            self.result.close()
            raise

    def sleeping_sample(self):
        if self.job is not None:
            raise RuntimeError("slot is executing")
        cpu, rss, _ = w._live(self.child.pid)
        return self.child.pid, cpu, rss

    def wake(self, number, program, payload, limits):
        if self.job is not None:
            raise RuntimeError("worker busy")
        wire = w._wire(program, payload, limits)
        started = clock()
        self.job = w._Job(self.child, self.result, started, limits, w.Sample(w.RUNNING, 0, 0, 0, 0))
        def run():
            # A stopped worker may never drain its pipe. Keep all parent watchdogs
            # active during submission, including the legal 1 MiB maximum input.
            pending=memoryview(wire)
            stream=self.child.stdin
            fd=stream.fileno()
            os.set_blocking(fd,False)
            try:
                while True:
                    if pending:
                        try:
                            pending=pending[os.write(fd,pending):]
                        except BlockingIOError:
                            pass
                        except BrokenPipeError:
                            pending=pending[len(pending):]
                        if not pending:
                            stream.close()
                    with self.lock:
                        w.WorkerSupervisor._advance(self, self.job)
                        if self.job.sample.state not in (w.RUNNING, w.PAUSED):
                            break
                    time.sleep(.002)  # Resource watchdog exists only while a job is active.
            finally:
                stream.close()
                self.mailbox.send("done", (self.number, number))
        self.thread = threading.Thread(target=run, name=f"reflex-active-{self.number}")
        self.thread.start()
        return started

    # v6 checks exit status, unprivileged UID, sandbox flag, output length and all quotas.
    _finish = w.WorkerSupervisor._finish

    def usage(self):
        with self.lock:
            if self.job is None or self.job.sample.state not in (w.RUNNING, w.PAUSED):
                return 0, 0
            return w._live(self.child.pid)[:2]

    def sleep_or_wake(self, sleep):
        with self.lock:
            if self.job is None:
                return False
            w.WorkerSupervisor._advance(self, self.job)
            sample=self.job.sample
            if sleep and sample.state == w.RUNNING:
                os.kill(self.child.pid, signal.SIGSTOP)
                _, status, usage = os.wait4(self.child.pid, os.WUNTRACED)
                if not os.WIFSTOPPED(status):
                    self._finish(self.job,status,usage)
                    return False
                self.job.sample=w.Sample(w.PAUSED,sample.cpu_ns,sample.wall_ns,sample.rss_bytes,sample.peak_rss_bytes)
                return True
            if not sleep and sample.state == w.PAUSED:
                os.kill(self.child.pid,signal.SIGCONT)
                self.job.sample=w.Sample(w.RUNNING,sample.cpu_ns,sample.wall_ns,sample.rss_bytes,sample.peak_rss_bytes)
                return True
            return False

    def cancel(self):
        with self.lock:
            if self.job is not None and self.job.sample.state in (w.RUNNING, w.PAUSED):
                self.job.requested_reason = w.USER_CANCEL
                os.kill(self.child.pid, signal.SIGKILL)

    def collect(self):
        self.thread.join()
        sample = self.job.sample
        if sample.state == w.RUNNING:
            raise RuntimeError("worker monitor failed")
        self.thread = self.job = None
        self._spawn()
        return sample

    def close(self):
        if self.job is not None:
            self.cancel()
            self.thread.join()
        else:
            self.child.stdin.close()
            self.child.wait()
            self.result.close()
