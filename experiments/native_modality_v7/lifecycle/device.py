"""Transactional finite score graphs with a fourth result naming a job-relative wake age."""
from copy import deepcopy
from dataclasses import replace
from enum import IntEnum
import hashlib
import struct
from experiments.native_modality_v6.schedule_abi import (
    A, BOOL, E, Field, HANDLE, INT, MALFORMED, MAX_NODES, OK, Op, PolicyDevice,
    QUOTA, TYPE, require,
)

CATALOG = tuple((100 + k, k, k) for k in range(1, 8))
INTERACTIVE_PENDING = 10
COST = 11
NO_ACTION = (False, 0, False, -1)

class LifecycleDevice(PolicyDevice):
    def __init__(self):
        super().__init__(CATALOG)

    def dump(self):
        program = self.program
        packets = []
        if program.revision:
            handles = {kind: handle for handle, kind, _ in self.catalog()}
            packets = [(A.BEGIN, 0), *((A.ADD, *n) for n in program.nodes),
                       (A.SAVE, *program.returns), *((A.BIND, handles[e]) for e in program.events),
                       (A.COMMIT,)]
        body = bytearray(struct.pack("<II", program.revision, len(packets)))
        for packet in packets:
            body.extend(struct.pack(f"<B{len(packet)}i", len(packet), *packet))
        return b"V7LC" + hashlib.sha256(body).digest() + body

    @classmethod
    def load(cls, image):
        require(type(image) is bytes and 44 <= len(image) <= 2048 and image[:4] == b"V7LC")
        body = image[36:]
        require(hashlib.sha256(body).digest() == image[4:36])
        revision, count = struct.unpack_from("<II", body)
        require(revision < 1 << 31 and count <= MAX_NODES + 10 and bool(revision) == bool(count))
        pos = 8
        packets = []
        for _ in range(count):
            require(pos < len(body))
            size = body[pos]
            pos += 1
            require(1 <= size <= 6 and pos + 4 * size <= len(body))
            packets.append(struct.unpack_from(f"<{size}i", body, pos))
            pos += 4 * size
        require(pos == len(body))
        device = cls()
        if revision:
            device, _ = device.transaction(packets)
            require(device is not None)
            device.program = replace(device.program, revision=revision)
        return device

    def _step(self, packet):
        require(type(packet) in (tuple, list) and 1 <= len(packet) <= 6)
        require(all(isinstance(x, int) and not isinstance(x, bool) and -(1 << 31) <= x < (1 << 31) for x in packet))
        op, *args = packet
        draft = self.draft
        if op == A.ADD and len(args) == 2 and args[0] == Op.FIELD and args[1] in (INTERACTIVE_PENDING, COST):
            require(draft is not None and not draft["bad"] and draft["returns"] is None)
            require(len(draft["nodes"]) < MAX_NODES, QUOTA)
            draft["nodes"].append(tuple(args))
            draft["types"].append(INT)
            return OK, len(draft["nodes"]), INT
        if op == A.SAVE:
            require(draft is not None and not draft["bad"] and len(args) == 4)
            last = args[-1]
            require(1 <= last <= len(draft["types"]), HANDLE)
            require(draft["types"][last - 1] == INT, TYPE)
            reply = super()._step((op, *args[:3]))
            draft["returns"] = tuple(args)
            return reply
        return super()._step(packet)

    def transaction(self, packets):
        """Install exactly one complete revision, leaving the old device intact on error."""
        if (type(packets) not in (tuple, list) or not 1 <= len(packets) <= MAX_NODES + 10
                or not packets[0] or not packets[-1]
                or type(packets[0]) not in (tuple,list) or type(packets[-1]) not in (tuple,list)
                or packets[0][0] != A.BEGIN or packets[-1] != (A.COMMIT,) and packets[-1] != [A.COMMIT]):
            return None, [(MALFORMED,)]
        candidate = deepcopy(self)
        replies = [candidate.step(row) for row in packets]
        valid = all(reply[0] == OK for reply in replies) and candidate.program.revision == self.program.revision + 1 and candidate.draft is None
        return candidate if valid else None, replies

    def decide(self, fields):
        if len(fields) != 11 or any(type(x) is not int and not isinstance(x, IntEnum) for x in fields):
            raise ValueError("expected eleven numerical observation fields")
        if fields[Field.EVENT - 1] not in self.program.events:
            return NO_ACTION
        values = [0]
        for op, *inputs in self.program.nodes:
            if op == Op.CONST:
                value = inputs[0]
            elif op == Op.FIELD:
                value = fields[inputs[0] - 1]
            else:
                x = [values[i] for i in inputs]
                if op == Op.EQ: value = x[0] == x[1]
                elif op == Op.LT: value = x[0] < x[1]
                elif op == Op.LE: value = x[0] <= x[1]
                elif op == Op.AND: value = x[0] and x[1]
                elif op == Op.OR: value = x[0] or x[1]
                elif op == Op.NOT: value = not x[0]
                elif op == Op.SELECT: value = x[1] if x[0] else x[2]
                elif op == Op.ADD: value = max(-(1<<31), min((1<<31)-1, x[0]+x[1]))
                else: raise ValueError("unknown opcode in trusted graph")
            values.append(value)
        eligible, rank, retry, wake = (values[i] for i in self.program.returns)
        return bool(eligible), int(rank), bool(retry), int(wake)
