"""Zero-App 160x120 guest frame, executed only in Unicorn's x86-64 CPU."""
from dataclasses import dataclass
import os
from pathlib import Path
import resource
import struct
import subprocess
import sys

import unicorn as uc
from unicorn import x86_const as x86

CODE = 0x10010000
ABI = 0x10000000
RETURN = 0x10020010
DATA = 0x10100000
STACK = 0x10300000
FB = 0x20400000
PAGE = 4096
MAX_CODE = MAX_STATE = STACK_SIZE = 65536
WIDTH, HEIGHT = 160, 120
PIXEL_BYTES = WIDTH * HEIGHT * 4
MAX_FUEL = 16_000_000
MAX_TIMEOUT_US = 2_000_000
REG_NAMES = ("rax", "rbx", "rcx", "rdx", "rsi", "rdi", "rbp", "rsp",
             "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15",
             "rip", "rflags")
REG_IDS = tuple(getattr(x86, "UC_X86_REG_" + name.upper()) for name in REG_NAMES)


class FrameFault(ValueError):
    """A frame failed. None of its partial writes may be published."""


@dataclass(frozen=True)
class Frame:
    state: bytes
    pixels: bytes
    regs: dict[str, int]
    status: int
    stack: bytes


def _pages(size):
    return (size + PAGE - 1) // PAGE * PAGE


def run_frame(code: bytes, state: bytes, tick: int, keys: int, pixels: bytes | None = None,
              *, fuel=MAX_FUEL, timeout_us=MAX_TIMEOUT_US, stack: bytes | None = None) -> Frame:
    """Run one frame against copies and return a complete immutable successor snapshot."""
    if not (0 < len(code) <= MAX_CODE and 0 < len(state) <= MAX_STATE):
        raise FrameFault("code or arena size outside limits")
    if not (0 <= tick < 2**32 and 0 <= keys < 32):
        raise FrameFault("invalid clock or input bits")
    if not (1 <= fuel <= MAX_FUEL and 1 <= timeout_us <= MAX_TIMEOUT_US):
        raise FrameFault("invalid execution budget")
    if pixels is not None and len(pixels) != PIXEL_BYTES:
        raise FrameFault("invalid framebuffer size")
    if stack is not None and len(stack) != STACK_SIZE:
        raise FrameFault("invalid stack size")

    cpu = uc.Uc(uc.UC_ARCH_X86, uc.UC_MODE_64)
    cpu.ctl_set_tcg_buffer_size(16 << 20)
    rw = uc.UC_PROT_READ | uc.UC_PROT_WRITE
    rx = uc.UC_PROT_READ | uc.UC_PROT_EXEC
    cpu.mem_map(CODE, _pages(len(code)), rx)
    cpu.mem_write(CODE, code)
    cpu.mem_map(ABI, PAGE, uc.UC_PROT_READ)
    cpu.mem_write(ABI, struct.pack("<QQQQII", FB, WIDTH * 4, tick, ABI + 0x40, WIDTH, HEIGHT))
    cpu.mem_map(DATA, _pages(len(state)), rw)
    cpu.mem_write(DATA, state)
    cpu.mem_map(FB, _pages(PIXEL_BYTES), rw)
    if pixels is not None:
        cpu.mem_write(FB, pixels)
    cpu.mem_map(STACK, STACK_SIZE, rw)
    if stack is not None:
        cpu.mem_write(STACK, stack)
    rsp = STACK + STACK_SIZE - 8
    cpu.mem_write(rsp, struct.pack("<Q", RETURN))
    for reg, value in ((x86.UC_X86_REG_RSP, rsp), (x86.UC_X86_REG_R12, tick),
                       (x86.UC_X86_REG_R13, keys), (x86.UC_X86_REG_R14, WIDTH * 4),
                       (x86.UC_X86_REG_R15, FB), (x86.UC_X86_REG_RFLAGS, 0x202)):
        cpu.reg_write(reg, value)
    # No trampoline page: 'until' is the exact frame return address. Guest OS
    # syscalls are never translated into host syscalls; INT 80 is only a yield.
    completed = False
    reason = None

    def reject(message):
        nonlocal reason
        reason = message
        cpu.emu_stop()

    def interrupt(machine, number, _):
        nonlocal completed
        if number == 0x80:
            completed = True
            machine.emu_stop()
        else:
            reject(f"guest interrupt {number}")

    def forbidden(*_):
        reject("forbidden system instruction")
        return 0

    hooks = [cpu.hook_add(uc.UC_HOOK_INTR, interrupt)]
    for insn in (x86.UC_X86_INS_IN, x86.UC_X86_INS_OUT,
                 x86.UC_X86_INS_SYSCALL, x86.UC_X86_INS_SYSENTER):
        hooks.append(cpu.hook_add(uc.UC_HOOK_INSN, forbidden, aux1=insn))

    def check_access(_, access, address, size, value, limit):
        if address + size > limit:
            reject("memory access crosses allocation boundary")

    def check_code(_, address, size, limit):
        if address + size > limit:
            reject("instruction crosses code boundary")

    # Page permissions handle alignment and all fully absent pages. Sub-page
    # allocations have an extra exact bound, including overlapping accesses.
    for base, size in ((FB, PIXEL_BYTES), (DATA, len(state)), (CODE, len(code))):
        if size % PAGE:
            end = base + size
            hooks.append(cpu.hook_add(uc.UC_HOOK_MEM_READ | uc.UC_HOOK_MEM_WRITE, check_access,
                                      end, begin=max(base, end - 64), end=base + _pages(size) - 1))
    hooks.append(cpu.hook_add(uc.UC_HOOK_CODE, check_code, CODE + len(code),
                              begin=max(CODE, CODE + len(code) - 15), end=CODE + _pages(len(code)) - 1))
    try:
        cpu.emu_start(CODE, RETURN, timeout=timeout_us, count=fuel)
    except uc.UcError as error:
        raise FrameFault(f"guest fault at {cpu.reg_read(x86.UC_X86_REG_RIP):#x}: {error}") from error
    finally:
        # Binding callbacks own strong references to the engine. Without explicit
        # removal, batch evaluators retain JIT regions until Python's cyclic GC.
        for hook in hooks:
            cpu.hook_del(hook)
    if reason:
        raise FrameFault(reason)
    regs = dict(zip(REG_NAMES, cpu.reg_read_batch(REG_IDS)))
    if not completed and regs["rip"] != RETURN:
        raise FrameFault("frame stopped without yield (fault, time or instruction limit)")
    if regs["rax"] not in (0, 1):
        raise FrameFault("invalid frame status")
    return Frame(bytes(cpu.mem_read(DATA, len(state))), bytes(cpu.mem_read(FB, PIXEL_BYTES)),
                 regs, regs["rax"], bytes(cpu.mem_read(STACK, STACK_SIZE)))


_INPUT = struct.Struct("<IIIB")
_REGS = struct.Struct("<" + "Q" * len(REG_NAMES))


def run_worker(code, state, tick, keys, pixels, stack):
    """Keep emulator crashes and its CPU budget outside the persistent store process."""
    data = _INPUT.pack(len(code), len(state), tick, keys) + code + state + pixels + stack
    try:
        p = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--worker"],
                           input=data, capture_output=True, timeout=5, check=False,
                           cwd="/", env={"PATH": "/usr/bin:/bin", "PYTHONNOUSERSITE": "1"})
    except (OSError, subprocess.TimeoutExpired) as error:
        raise FrameFault("frame worker terminated or exceeded wall limit") from error
    total = _REGS.size + len(state) + PIXEL_BYTES + STACK_SIZE
    if p.returncode or len(p.stdout) != total:
        raise FrameFault("guest frame failed")
    regs = dict(zip(REG_NAMES, _REGS.unpack_from(p.stdout)))
    state_end = _REGS.size + len(state)
    return Frame(p.stdout[_REGS.size:state_end], p.stdout[state_end:state_end + PIXEL_BYTES],
                 regs, regs["rax"], p.stdout[-STACK_SIZE:])


def _worker():
    if sys.platform.startswith("linux") and os.geteuid() == 0:
        # Container images often default to root. The worker needs neither a
        # privileged uid nor supplementary groups to run a guest frame.
        os.setgroups([])
        os.setgid(65534)
        os.setuid(65534)
    resource.setrlimit(resource.RLIMIT_CPU, (3, 3))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    if sys.platform.startswith("linux"):
        resource.setrlimit(resource.RLIMIT_AS, (1536 << 20, 1536 << 20))
    header = sys.stdin.buffer.read(_INPUT.size)
    ncode, arena, tick, keys = _INPUT.unpack(header)
    if not (0 < ncode <= MAX_CODE and 0 < arena <= MAX_STATE):
        return 2
    read = sys.stdin.buffer.read
    code, state, pixels, stack = read(ncode), read(arena), read(PIXEL_BYTES), read(STACK_SIZE)
    if len(stack) != STACK_SIZE or read(1):
        return 2
    try:
        frame = run_frame(code, state, tick, keys, pixels, stack=stack)
    except FrameFault:
        return 3
    sys.stdout.buffer.write(_REGS.pack(*[frame.regs[r] for r in REG_NAMES]) +
                            frame.state + frame.pixels + frame.stack)
    return 0


if __name__ == "__main__" and sys.argv[1:] == ["--worker"]:
    raise SystemExit(_worker())
