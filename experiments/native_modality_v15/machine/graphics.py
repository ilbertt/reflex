"""Input and screenshot transport for an already selected guest image.

The client provides keyboard and pointer events and reads the VGA device.
There is no application logic or model here. Serial is a receipt channel.
"""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import socket
import time


@contextmanager
def _monitor(path):
    with socket.socket(socket.AF_UNIX) as sock:
        sock.settimeout(20)
        sock.connect(path)
        with sock.makefile("rb") as stream:
            def command(name, **args):
                obj = {"execute": name, "arguments": args}
                sock.sendall(json.dumps(obj).encode() + b"\n")
                while True:
                    line = stream.readline()
                    if not line:
                        raise EOFError("QMP closed")
                    row = json.loads(line)
                    if "error" in row:
                        raise ValueError(row)
                    if "return" in row:
                        return row["return"]

            command("qmp_capabilities")
            yield command


_CODES = dict(zip(" \r\b\t-=[];'\x60\\,./",
                  "spc ret backspace tab minus equal bracket_left bracket_right "
                  "semicolon apostrophe grave_accent backslash comma dot slash".split()))
_SHIFT = dict(zip("!@#$%^&*()_+{}:\"~|<>?", "1234567890-=[];'\x60\\,./"))


def _send(qmp, character):
    key = _SHIFT.get(character, character.lower())
    if not key.isascii() or not (key.isalnum() or key in _CODES):
        raise ValueError("unavailable keyboard character")
    names = (["shift"] if key != character else []) + [_CODES.get(key, key)]
    events = [{"type": "key", "data": {"down": down, "key": {"type":"qcode","data":name}}}
              for down in (True, False) for name in (names if down else names[::-1])]
    qmp("input-send-event", events=events)


def graphical(t, folder, recording=None):
    """Call before entering the v14 Terminal or FirmwareTerminal context.

    The caller owns folder (including the QMP socket). Use a short path.
    """
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    addr = str(folder / ("qmp-" + os.urandom(4).hex()))
    if len(os.fsencode(addr)) >= 104 or "," in addr:
        raise ValueError("use a shorter QMP folder without commas")
    if "VGA" not in t.command:
        t.command += ["-device", "VGA"]
    t.command += ["-qmp", f"unix:{addr},server=on,wait=off"]
    if recording:
        recording.mkdir(parents=True,exist_ok=True)
    def capture(qmp):
        if recording:
            dest=recording/f"{time.monotonic_ns()}.ppm"
            qmp("screendump", filename=str(dest.resolve()))

    def shot(path):
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with _monitor(addr) as qmp:
            # PPM is the default, older QEMU releases reject an explicit format.
            qmp("screendump", filename=str(dest.resolve()))
            if recording:
                os.link(dest, recording/f"{time.monotonic_ns()}.ppm")
        return dest

    def type_line(text, interval=None):
        if not text or "\r" in text or "\n" in text:
            raise ValueError("one nonempty keyboard line")
        if interval is None:
            interval = float(os.environ.get("REFLEX_KEY_SECONDS", "0.025"))
        t.transcript.append(dict(direction="keyboard", ns=time.monotonic_ns()-t.start, line=text))
        with _monitor(addr) as qmp:
            for index,c in enumerate(text):
                _send(qmp, c)
                time.sleep(interval)
                if index%4==0 or index==len(text)-1:
                    capture(qmp)
            _send(qmp, "\r")
        rows = []
        while True:
            row = t._line()
            if row.startswith("EVENT "):
                t.events.append(row)
            else:
                rows.append(row)
            if row.startswith("DONE "):
                if recording:
                    with _monitor(addr) as qmp:
                        capture(qmp)
                return rows

    def click(dx, dy):
        """Relative movement, then left press and release. Read receipts separately."""
        t.transcript.append(dict(direction="mouse", ns=time.monotonic_ns()-t.start, dx=dx, dy=dy))
        with _monitor(addr) as qmp:
            while dx or dy:
                x, y = (min(100, max(-100, v)) for v in (dx, dy))
                qmp("input-send-event", events=[
                    {"type":"rel","data":{"axis":"x","value":x}},
                    {"type":"rel","data":{"axis":"y","value":y}},
                ])
                dx -= x
                dy -= y
                time.sleep(.045)
            for down in (True, False):
                qmp("input-send-event", events=[
                    {"type":"btn","data":{"button":"left","down":down}}
                ])
                time.sleep(.060)
                capture(qmp)

    t.shot, t.type_line, t.click = shot, type_line, click
    return t
