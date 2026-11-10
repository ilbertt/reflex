"""Deterministic SSA dataflow VM and verified NCM-to-dataflow compilation.

Values are immutable and receive runtime-owned identities. Static value
references are definition-site indices; negative references -r-1 denote the
sixteen explicit initial inputs. PHI instructions implement loop-carried state.
The online controller emits DFAction objects containing runtime value handles,
never static references or destination registers.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable
import json

import numpy as np

from ncm.vm import Action as NAction
from ncm.vm import MEM_BASE, MEM_WORDS, N_REGS, s32, u32

MAX_ACTIONS = 256
MAX_VALUES = 288  # sixteen inputs plus at most 256 value-producing actions
OPS = (
    "CONST", "ADD", "SUB", "AND", "OR", "XOR", "SHL", "SHR", "EQ", "LT",
    "LOAD", "STORE", "SELECT", "PHI", "BRANCH", "RETURN", "HALT",
)
OP_INDEX = {op: i for i, op in enumerate(OPS)}
BINARY = {"ADD", "SUB", "AND", "OR", "XOR", "SHL", "SHR", "EQ", "LT"}
VALUE_OPS = BINARY | {"CONST", "LOAD", "SELECT", "PHI"}


class DataflowFault(RuntimeError):
    """Invalid dependency, memory access, control flow, or execution bound."""


@dataclass(frozen=True)
class DFAction:
    op: str
    src1: int = -1
    src2: int = -1
    src3: int = -1
    imm: int = 0

    def __post_init__(self):
        if self.op not in OP_INDEX:
            raise ValueError(self.op)

    def to_dict(self) -> dict:
        return {"op": self.op, "src1": self.src1, "src2": self.src2,
                "src3": self.src3, "imm": self.imm}

    @classmethod
    def from_dict(cls, value: dict) -> "DFAction":
        return cls(**value)


@dataclass(frozen=True)
class Value:
    handle: int
    content: int
    creation_op: str
    dependencies: tuple[int, ...]
    creation_step: int
    creation_index: int
    input_index: int = -1


@dataclass(frozen=True)
class DFInstruction:
    op: str
    srcs: tuple[int, ...] = ()
    imm: int = 0
    block: int = 0
    origin_pc: int = -1
    incoming: tuple[tuple[int, int], ...] = ()  # (predecessor block, static ref)

    @property
    def produces_value(self) -> bool:
        return self.op in VALUE_OPS

    def to_dict(self) -> dict:
        return {"op": self.op, "srcs": self.srcs, "imm": self.imm,
                "block": self.block, "origin_pc": self.origin_pc,
                "incoming": self.incoming}

    @classmethod
    def from_dict(cls, value: dict) -> "DFInstruction":
        return cls(value["op"], tuple(value["srcs"]), value["imm"], value["block"],
                   value["origin_pc"], tuple(tuple(x) for x in value["incoming"]))


@dataclass(frozen=True)
class DFProgram:
    instructions: tuple[DFInstruction, ...]
    output_count: int
    block_starts: tuple[int, ...]

    def __len__(self) -> int:
        return len(self.instructions)

    def to_dict(self) -> dict:
        return {"instructions": [x.to_dict() for x in self.instructions],
                "output_count": self.output_count, "block_starts": self.block_starts}

    @classmethod
    def from_dict(cls, value: dict) -> "DFProgram":
        return cls(tuple(DFInstruction.from_dict(x) for x in value["instructions"]),
                   value["output_count"], tuple(value["block_starts"]))

    def action(self, machine: "DataflowMachine") -> DFAction:
        instruction = self.instructions[machine.pc]
        if instruction.op == "PHI" and instruction.incoming:
            incoming = dict(instruction.incoming)
            if machine.predecessor not in incoming:
                raise DataflowFault(
                    f"PHI at {machine.pc} has no predecessor {machine.predecessor}")
            refs = (incoming[machine.predecessor],)
        else:
            refs = instruction.srcs
        handles = [machine.definition(ref) for ref in refs]
        handles += [-1] * (3 - len(handles))
        return DFAction(instruction.op, *handles, instruction.imm)

    def run(self, initial: "DataflowMachine", max_steps: int = MAX_ACTIONS) -> "DataflowMachine":
        machine = initial.clone()
        current_block = machine.current_block
        for _ in range(max_steps):
            if machine.halted:
                return machine
            if not 0 <= machine.pc < len(self.instructions):
                raise DataflowFault(f"PC {machine.pc} outside {len(self.instructions)} actions")
            instruction = self.instructions[machine.pc]
            if instruction.block != current_block:
                machine.predecessor = current_block
                machine.current_block = current_block = instruction.block
            machine.step(self.action(machine), site=machine.pc)
        raise DataflowFault(f"program did not halt in {max_steps} steps")


class DataflowMachine:
    """Online executable dataflow state with exact little-endian word memory."""
    def __init__(self, inputs: Iterable[int], memory_words: Iterable[int]):
        inputs = list(inputs)
        memory_words = list(memory_words)
        if len(inputs) != N_REGS or len(memory_words) != MEM_WORDS:
            raise ValueError("expected 16 inputs and 64 memory words")
        self.values: dict[int, Value] = {}
        self.defs: dict[int, int] = {}
        self.next_handle = 0
        self.creation_counter = 0
        for index, content in enumerate(inputs):
            handle = self._allocate()
            self.values[handle] = Value(handle, u32(content), "INPUT", (), 0, index, index)
            self.defs[-index - 1] = handle
        self.memory = bytearray(np.asarray([u32(x) for x in memory_words],
                                           dtype="<u4").tobytes())
        self.pc = 0
        self.steps = 0
        self.halted = False
        self.outputs: list[int] = []
        self.last_op = -1
        self.last_fault = False
        self.predecessor = -1
        self.current_block = 0
        self.uses: dict[int, int] = {handle: 0 for handle in self.values}

    def _allocate(self) -> int:
        if self.next_handle >= MAX_VALUES:
            raise DataflowFault("value identity capacity exhausted")
        handle = self.next_handle
        self.next_handle += 1
        return handle

    def clone(self) -> "DataflowMachine":
        other = object.__new__(DataflowMachine)
        other.values = dict(self.values)
        other.defs = dict(self.defs)
        other.next_handle = self.next_handle
        other.creation_counter = self.creation_counter
        other.memory = bytearray(self.memory)
        other.pc = self.pc
        other.steps = self.steps
        other.halted = self.halted
        other.outputs = list(self.outputs)
        other.last_op = self.last_op
        other.last_fault = self.last_fault
        other.predecessor = self.predecessor
        other.current_block = self.current_block
        other.uses = dict(self.uses)
        return other

    def content(self, handle: int) -> int:
        if handle not in self.values:
            raise DataflowFault(f"unknown value handle {handle}")
        return self.values[handle].content

    def definition(self, ref: int) -> int:
        if ref not in self.defs:
            raise DataflowFault(f"definition {ref} is not available at PC {self.pc}")
        handle = self.defs[ref]
        if handle not in self.values:
            raise DataflowFault(f"definition {ref} has stale handle {handle}")
        return handle

    def _address(self, address: int) -> int:
        offset = address - MEM_BASE
        if offset < 0 or offset + 4 > MEM_WORDS * 4 or offset % 4:
            raise DataflowFault(f"unaligned/out-of-sandbox address 0x{address:x}")
        return offset

    def _validate(self, action: DFAction) -> tuple[int, ...]:
        if self.halted:
            raise DataflowFault("cannot execute after HALT")
        if self.steps >= MAX_ACTIONS:
            raise DataflowFault("execution step limit")
        if not 0 <= self.pc < MAX_ACTIONS:
            raise DataflowFault("program counter out of bounds")
        count = {"CONST": 0, "STORE": 2, "SELECT": 3, "BRANCH": 1,
                 "RETURN": 1, "HALT": 0}.get(action.op, 2)
        if action.op in ("LOAD", "PHI"):
            count = 1
        handles = (action.src1, action.src2, action.src3)[:count]
        for handle in handles:
            self.content(handle)
        if action.op == "CONST" and not -2048 <= action.imm <= 2047:
            raise DataflowFault("CONST immediate outside signed 12-bit range")
        if action.op in ("LOAD", "STORE"):
            self._address(self.content(action.src1))
        if action.op == "BRANCH":
            if not -128 <= action.imm <= 127:
                raise DataflowFault("branch offset outside signed 8-bit range")
            target = self.pc + action.imm if self.content(action.src1) != 0 else self.pc + 1
            if not 0 <= target < MAX_ACTIONS:
                raise DataflowFault("branch target out of bounds")
        if self.op_creates_value(action.op) and self.next_handle >= MAX_VALUES:
            raise DataflowFault("value identity capacity exhausted")
        return handles

    @staticmethod
    def op_creates_value(op: str) -> bool:
        return op in VALUE_OPS

    def step(self, action: DFAction, site: int | None = None) -> int | None:
        handles = self._validate(action)
        op = action.op
        next_pc = self.pc + 1
        result = None
        if op == "CONST":
            result = u32(action.imm)
        elif op in BINARY:
            a, b = self.content(action.src1), self.content(action.src2)
            if op == "ADD": result = a + b
            elif op == "SUB": result = a - b
            elif op == "AND": result = a & b
            elif op == "OR": result = a | b
            elif op == "XOR": result = a ^ b
            elif op == "SHL": result = a << (b & 31)
            elif op == "SHR": result = a >> (b & 31)
            elif op == "EQ": result = int(a == b)
            else: result = int(s32(a) < s32(b))
            result = u32(result)
        elif op == "LOAD":
            offset = self._address(self.content(action.src1))
            result = int.from_bytes(self.memory[offset:offset + 4], "little")
        elif op == "SELECT":
            result = self.content(action.src2 if self.content(action.src1) != 0 else action.src3)
        elif op == "PHI":
            result = self.content(action.src1)
        elif op == "STORE":
            offset = self._address(self.content(action.src1))
            self.memory[offset:offset + 4] = u32(self.content(action.src2)).to_bytes(4, "little")
        elif op == "BRANCH":
            if self.content(action.src1) != 0:
                next_pc = self.pc + action.imm
        elif op == "RETURN":
            self.outputs.append(self.content(action.src1))
        elif op == "HALT":
            self.halted = True
        for handle in handles:
            self.uses[handle] += 1
        created = None
        if result is not None:
            created = self._allocate()
            self.creation_counter += 1
            self.values[created] = Value(created, result, op, tuple(handles), self.steps,
                                         self.creation_counter)
            self.uses[created] = 0
            self.defs[self.pc if site is None else site] = created
        self.last_op = OP_INDEX[op]
        self.last_fault = False
        self.steps += 1
        self.pc = next_pc
        return created

    def memory_words(self) -> tuple[int, ...]:
        array = np.frombuffer(bytes(self.memory), dtype="<u4")
        return tuple(int(x) for x in array)

    def relabelled(self, mapping: dict[int, int]) -> "DataflowMachine":
        """Return an equivalent state with different arbitrary value identities."""
        if set(mapping) != set(self.values) or len(set(mapping.values())) != len(mapping):
            raise ValueError("handle mapping must be a bijection over live values")
        if any(not 0 <= new < MAX_VALUES for new in mapping.values()):
            raise ValueError("relabeled handle outside capacity")
        other = self.clone()
        other.values = {}
        for old, value in self.values.items():
            new = mapping[old]
            other.values[new] = Value(new, value.content, value.creation_op,
                                     tuple(mapping[x] for x in value.dependencies),
                                     value.creation_step, value.creation_index,
                                     value.input_index)
        other.defs = {ref: mapping[handle] for ref, handle in self.defs.items()}
        other.uses = {mapping[handle]: count for handle, count in self.uses.items()}
        # Dense relabeling keeps the same next allocation; sparse mappings use
        # the first free identity rather than colliding with an existing value.
        candidate = self.next_handle
        while candidate in other.values:
            candidate += 1
        if candidate >= MAX_VALUES:
            # _allocate raises only if another value is actually required.
            candidate = MAX_VALUES
        other.next_handle = candidate
        return other

    def ordered_handles(self, permutation: Iterable[int] | None = None) -> list[int]:
        handles = list(self.values)
        if permutation is None:
            return handles
        permutation = list(permutation)
        if sorted(permutation) != list(range(len(handles))):
            raise ValueError("observation permutation must cover every value slot")
        return [handles[i] for i in permutation]

    def state_dict(self) -> dict:
        return {"values": [self.values[h].__dict__ for h in self.values],
                "memory": list(self.memory_words()), "pc": self.pc, "steps": self.steps,
                "halted": self.halted, "outputs": list(self.outputs),
                "last_op": self.last_op, "last_fault": self.last_fault}


# ---- Pruned static SSA conversion of the verified Experiment 4 programs ----

@dataclass
class _Node:
    op: str
    block: int
    origin_pc: int
    refs: tuple[object, ...] = ()
    imm: int = 0
    phi_reg: int = -1
    incoming: dict[int, object] = field(default_factory=dict)


def _uses_defs(action: NAction) -> tuple[set[int], set[int]]:
    if action.op == "CONST": return set(), {action.dst}
    if action.op in {"ADD", "SUB", "AND", "OR", "XOR", "SHL", "SHR", "EQ", "LT"}:
        return {action.src1, action.src2}, {action.dst}
    if action.op == "LOAD": return {action.src1}, {action.dst}
    if action.op == "STORE": return {action.src1, action.src2}, set()
    if action.op == "BRANCH": return {action.src1}, set()
    return set(), set()


def compile_ncm(program: Iterable[NAction], outputs: Iterable[int]) -> DFProgram:
    code = list(program)
    outputs = tuple(outputs)
    if not code or code[-1].op != "HALT":
        raise ValueError("expected a final HALT")
    leaders = {0}
    for pc, action in enumerate(code):
        if action.op == "BRANCH":
            leaders.add(pc + action.imm); leaders.add(pc + 1)
    starts = sorted(x for x in leaders if 0 <= x < len(code))
    blocks = [(start, (starts[i + 1] if i + 1 < len(starts) else len(code)) - 1)
              for i, start in enumerate(starts)]
    block_of = {pc: b for b, (start, end) in enumerate(blocks) for pc in range(start, end + 1)}
    preds = [set() for _ in blocks]
    succs = [set() for _ in blocks]
    for b, (start, end) in enumerate(blocks):
        action = code[end]
        targets = []
        if action.op == "BRANCH": targets = [end + action.imm, end + 1]
        elif action.op != "HALT": targets = [end + 1]
        for target in targets:
            if target not in block_of: raise ValueError(f"invalid branch target {target}")
            succ = block_of[target]
            succs[b].add(succ); preds[succ].add(b)

    dominators = [{b} if b == 0 else set(range(len(blocks))) for b in range(len(blocks))]
    changed = True
    while changed:
        changed = False
        for b in range(1, len(blocks)):
            value = {b} | set.intersection(*(dominators[p] for p in preds[b]))
            if value != dominators[b]: dominators[b] = value; changed = True
    idom = {}
    for b in range(1, len(blocks)):
        idom[b] = max(dominators[b] - {b}, key=lambda d: len(dominators[d]))
    frontier = [set() for _ in blocks]
    for b in range(len(blocks)):
        if len(preds[b]) < 2: continue
        for p in preds[b]:
            runner = p
            while runner != idom.get(b):
                frontier[runner].add(b)
                runner = idom[runner]

    uses, defs = [], []
    for start, end in blocks:
        bu, bd = set(), set()
        for pc in range(start, end + 1):
            au, ad = _uses_defs(code[pc])
            if pc == len(code) - 1: au |= set(outputs)
            bu |= au - bd; bd |= ad
        uses.append(bu); defs.append(bd)
    live_in = [set() for _ in blocks]; live_out = [set() for _ in blocks]
    changed = True
    while changed:
        changed = False
        for b in reversed(range(len(blocks))):
            out = set().union(*(live_in[s] for s in succs[b])) if succs[b] else set()
            incoming = uses[b] | (out - defs[b])
            if out != live_out[b] or incoming != live_in[b]:
                live_out[b], live_in[b] = out, incoming; changed = True

    phi_regs = [set() for _ in blocks]
    all_defs = set().union(*(defs[b] for b in range(len(blocks))))
    for reg in all_defs:
        work = [b for b in range(len(blocks)) if reg in defs[b]]
        queued = set(work)
        while work:
            b = work.pop()
            for y in frontier[b]:
                if reg in live_in[y] and reg not in phi_regs[y]:
                    phi_regs[y].add(reg)
                    if y not in queued: queued.add(y); work.append(y)

    dom_children = [[] for _ in blocks]
    for b, parent in idom.items(): dom_children[parent].append(b)
    nodes = [[] for _ in blocks]
    phi_nodes = {}
    for b, regs in enumerate(phi_regs):
        for reg in sorted(regs):
            node = _Node("PHI", b, blocks[b][0], phi_reg=reg)
            nodes[b].append(node); phi_nodes[b, reg] = node

    def rename(block: int, stacks: list[list[object]]) -> None:
        pushed = []
        for reg in sorted(phi_regs[block]):
            stacks[reg].append(("phi", block, reg)); pushed.append(reg)
        start, end = blocks[block]
        for pc in range(start, end + 1):
            action = code[pc]
            refs = []
            for reg in (action.src1, action.src2):
                if reg in _uses_defs(action)[0]: refs.append(stacks[reg][-1])
            node = _Node(action.op, block, pc, tuple(refs), action.imm)
            if action.op == "HALT":
                for reg in outputs:
                    nodes[block].append(_Node("RETURN", block, pc, (stacks[reg][-1],)))
            nodes[block].append(node)
            if action.dst in _uses_defs(action)[1]:
                stacks[action.dst].append(("pc", pc)); pushed.append(action.dst)
        for succ in succs[block]:
            for reg in phi_regs[succ]:
                phi_nodes[succ, reg].incoming[block] = stacks[reg][-1]
        for child in dom_children[block]:
            rename(child, [list(stack) for stack in stacks])
        for reg in reversed(pushed): stacks[reg].pop()

    rename(0, [[("input", reg)] for reg in range(N_REGS)])
    ordered = [node for b in range(len(blocks)) for node in nodes[b]]
    key_index = {}
    for index, node in enumerate(ordered):
        if node.op == "PHI": key_index["phi", node.block, node.phi_reg] = index
        elif node.origin_pc >= 0 and node.op not in ("RETURN",):
            key_index["pc", node.origin_pc] = index
    block_entry = {b: next(i for i, n in enumerate(ordered) if n.block == b)
                   for b in range(len(blocks))}

    def resolve(ref: object) -> int:
        if ref[0] == "input": return -int(ref[1]) - 1
        return key_index[ref]

    instructions = []
    for index, node in enumerate(ordered):
        refs = tuple(resolve(ref) for ref in node.refs)
        incoming = tuple(sorted((pred, resolve(ref)) for pred, ref in node.incoming.items()))
        imm = node.imm
        if node.op == "BRANCH":
            target_block = block_of[node.origin_pc + code[node.origin_pc].imm]
            imm = block_entry[target_block] - index
        instructions.append(DFInstruction(node.op, refs, imm, node.block,
                                          node.origin_pc, incoming))
    return DFProgram(tuple(instructions), len(outputs), tuple(starts))
