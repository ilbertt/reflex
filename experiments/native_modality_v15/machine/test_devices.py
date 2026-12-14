"""Disconnected input, display and protection tests. Requires the probe fixture."""
import argparse
from pathlib import Path
import shutil
import tempfile
import subprocess
import time

from experiments.native_modality_v14.machine.transport import (
    Terminal, FirmwareTerminal, restore, save,
)
from .graphics import graphical, _monitor


def exercise(image, firmware=None):
    with tempfile.TemporaryDirectory() as work:
        if firmware:
            nvram = shutil.copyfile(Path(firmware)/"edk2-i386-vars.fd", Path(work)/"vars.fd")
            base = FirmwareTerminal(image, firmware, nvram)
        else:
            base = Terminal(image, timeout=10)
        with graphical(base, work) as t:
            rows = t.request("/inspect")
            display, = (r for r in rows if r.startswith("DISPLAY "))
            assert display in ("DISPLAY 1 1 1", "DISPLAY 2 1 1"), rows
            checks = t.request("/test")
            assert "FRAMEBUFFER_PROTECTION 7 7" in checks, checks
            assert "TEST 7 5 5 5 5 7 21 3 6 2 9" in checks, checks
            assert "WORKSPACE_CHECK 236 236" in checks, checks
            restore(t, save(t))
            data = t.shot(Path(work)/"desktop.ppm").read_bytes()
            pixels = data.split(b"\n", 3)[-1]
            assert len(pixels) == 800*600*3, data[:50]
            for x,y in ((0,0), (245,97), (799,599)):
                pos = (800*y+x)*3
                assert pixels[pos:pos+3] == bytes((x&255, y&255, 66))
            text = "aB /7-,.\b?!:='"
            t.timeout = 6
            rows = t.type_line(text)
            assert rows[:-1] == [f"DEVICE {ord(c)} 0 0 0" for c in text+"\r"], rows
            t.click(-23, 14)
            events = [t._line() for _ in range(3)]
            assert events == [f"DEVICE -1 377 314 {state}" for state in (0,1,0)], events
            print(display, "Verified pixels, CPL3 faults, watchdog, workspace, "
                  "snapshot, PS/2 typing, mouse movement, click and release.")


def exercise_uart_free(image, firmware=None):
    """Boot with no COM1. Observe the probe's marker at the PS/2 pointer."""
    with tempfile.TemporaryDirectory() as work:
        if firmware:
            nvram = shutil.copyfile(Path(firmware)/"edk2-i386-vars.fd", Path(work)/"vars.fd")
            base = FirmwareTerminal(image, firmware, nvram)
        else:
            base = Terminal(image)
        t = graphical(base, work)
        args = t.command
        args[args.index("-serial")+1] = "none"
        addr = args[args.index("-qmp")+1].split(",")[0][5:]
        with subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE) as vm:
            try:
                deadline = time.monotonic() + 90
                while time.monotonic() < deadline:
                    if vm.poll() is not None:
                        raise ValueError(vm.stderr.read().decode(errors="replace"))
                    if Path(addr).exists():
                        break
                    time.sleep(.05)
                screen = Path(work)/"pixels.ppm"
                with _monitor(addr) as qmp:
                    def pixel(x, y):
                        qmp("screendump", filename=str(screen), format="ppm")
                        data = screen.read_bytes()
                        offset = 3*(800*y+x)
                        if data.startswith(b"P6\n800 600\n255\n"):
                            return data.split(b"\n", 3)[-1][offset:offset+3]
                    while time.monotonic() < deadline:
                        if pixel(799,599) == bytes((31,87,66)):
                            break
                        time.sleep(.2)
                    else:
                        raise TimeoutError("no UART-free test frame")
                    qmp("input-send-event", events=[
                        {"type":"rel","data":{"axis":"x","value":-23}},
                        {"type":"rel","data":{"axis":"y","value":14}},
                    ])
                    time.sleep(.2)
                    assert pixel(377,314) == b"\xff"*3
                    print("Verified PS/2 pointer motion with no serial device.")
            finally:
                vm.terminate()
                try:
                    vm.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    vm.kill()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", type=Path)
    parser.add_argument("--firmware", type=Path, help="directory with QEMU edk2 ROMs for a fixture IMG")
    parser.add_argument("--uart-free", action="store_true", help="also boot without a serial device")
    args = parser.parse_args()
    exercise(args.probe, args.firmware)
    if args.uart_free:
        exercise_uart_free(args.probe, args.firmware)
