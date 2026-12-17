"""V26 guest extensions. Ordinary v25 packets retain their original framing."""
import struct
import time
from dataclasses import dataclass
from typing import Final, TypeAlias

from ..native_modality_v25 import wire

PHASES: Final = ("empty", "ready", "running", "suspended", "done", "failed", "cancelled")
EXTENSION: Final = 291
Word: TypeAlias = int | str | bool | None | list["Word"] | dict[str, "Word"]
View: TypeAlias = dict[str, Word]


class ProtocolError(RuntimeError):
    """A frame does not describe the expected, versioned guest state."""


def decode(words: list[int]) -> View:
    """Extract the verified state extension without relying on result aliases."""
    if not words or words[0] or len(words) < EXTENSION + 94:
        raise ProtocolError("Cannot read the neural control workspace.")
    base = wire.unpack(words[:-EXTENSION])
    receipt, committed, allocated, *tail = words[-EXTENSION:]
    offset = 18 + len(base["columns"]) * 6
    for i in range(4):
        fid = words[offset]
        if fid:
            fn = next(f for f in base["functions"] if f["id"] == fid)
            label = tail[272+i*4:276+i*4]
            fn["name"] = struct.pack("<4i", *label).rstrip(b"\0").decode("ascii")
        offset += 19 + 2 * words[offset+14]
    cells = [{"id": 301+i, "value": tail[i]} for i in range(8) if allocated & (1 << i)]
    objectives = []
    for i in range(4):
        mask, size, *raw = tail[8+i*66:8+(i+1)*66]
        if not 0 <= size <= 256 or not 0 <= mask <= 255 or bool(size) != bool(mask):
            raise ProtocolError("Invalid objective.")
        if mask:
            text = struct.pack("<64i", *raw)[:size].decode("ascii")
            objectives.append({"id": 401+i, "mask": mask, "text": text})
    return dict(base, receipt=receipt, committed=committed, cells=cells, objectives=objectives)


@dataclass(frozen=True, slots=True)
class Worker:
    handle: int
    phase: str
    remaining: int
    completed: int
    value: int
    error: int
    fuel: int
    operation: int
    operand: int

    @classmethod
    def parse(cls, handle: int, words: list[int]) -> "Worker":
        if len(words) != 8 or not 0 <= words[0] < len(PHASES):
            raise ProtocolError("Invalid worker observation.")
        return cls(handle, PHASES[words[0]], *words[1:])


class Machine(wire.Machine):
    """Serial owner; caller holds lock across revalidation and dispatch."""

    def exchange(self, words: list[int]) -> list[int]:
        with self.lock:
            start = time.monotonic_ns()
            self.socket.sendall(wire.pack(words))
            raw = wire.response(self.socket)
            self.elapsed.append((time.monotonic_ns() - start) / 1e6)
            del self.elapsed[:-4096]
            return raw

    def request(self, words: list[int]) -> View:
        with self.lock:
            if words[0] == 0:
                return decode(self.exchange([30, 0, 0]))
            if 30 <= words[0] <= 37:
                raise ProtocolError("Use the typed immediate channel.")
            response = wire.unpack(self.exchange(words))
            current = self.state()
            if (response["revision"], response["tx"]) != (current["revision"], current["tx"]):
                raise ProtocolError("Workspace changed during readback.")
            return current

    def immediate(self, words: list[int]) -> list[int]:
        if not 31 <= words[0] <= 37:
            raise ProtocolError("Not an immediate operation.")
        raw = self.exchange(words)
        if raw[0]:
            raise wire.Refused(raw[0], self.state())
        return raw[1:]

    def workers(self, revision: int, tx: int = 0) -> tuple[Worker, Worker]:
        raw = self.immediate([37, revision, tx])
        return Worker.parse(201, raw[:8]), Worker.parse(202, raw[8:])
