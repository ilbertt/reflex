"""Zero-training Reflex: TypeSafe's Jev as the per-cycle decision engine.

Same grounded loop as ``demo.run_grounded`` — read CPU state, decide one
instruction, write it at PC, step Unicorn, repeat — but the decision is one
``system_one`` call instead of a forward pass through the trained adapters.
The instruction is decomposed into five Choice questions (opcode, rd, rs1,
rs2, immediate) answered in a single request; the chosen labels are
assembled into a 32-bit RV32I word. Every label is a valid field value, so
the model can't emit an unknown opcode — but a combination can still be
invalid (e.g. ADDI with 0x5000), which ends the run like any other error.

Backends share the ``system_one(state, questions, model=...)`` interface:
  jev      TypeSafe's hosted Jev (``typesafe_sdk.TypeSafeClient``);
           needs TYPESAFE_API_KEY.
  adapter  ``system_one_adapter`` over an OpenAI-compatible endpoint —
           by default Qwen2.5-Coder-7B served by Ollama.

Usage:
    pip install -e '.[jev]'
    ollama pull qwen2.5-coder:7b && OLLAMA_CONTEXT_LENGTH=16384 ollama serve
    python -m reflex.jev_inference                      # jev if key set, else adapter
    python -m reflex.jev_inference --tasks 'say hi' --max-cycles 20
    python -m reflex.jev_inference --two-stage          # opcode first, then operands
"""
import argparse
import json
import os
import time
from pathlib import Path

from system_one_adapter import SystemOneAdapterClient
from system_one_adapter.providers import ProviderResult
from system_one_adapter.providers.base import render_messages, translating
from system_one_adapter.providers.openai import OpenAIProvider
from typesafe_sdk import Choice, TypeSafeClient, TypeSafeError
from typesafe_sdk.constants import API_KEY_ENV

from .programs import DISPLAY_BASE, SRC_OFFSET, check
from .riscv import (
    DATA_BASE, HALT_INSTR, PROGRAM_START, Rv32i,
    add, addi, and_, beq, bge, blt, bne, jal, lui, lw, or_, r_type, sb, sll,
    sub, sw, xor_,
)


# ── Instruction vocabulary ────────────────────────────────────────────
# Each dict maps a Choice label to the description Jev sees for it.

OPCODES = {
    'ADDI':   'rd = rs1 + immediate',
    'ADD':    'rd = rs1 + rs2',
    'SUB':    'rd = rs1 - rs2',
    'AND':    'rd = rs1 & rs2',
    'OR':     'rd = rs1 | rs2',
    'XOR':    'rd = rs1 ^ rs2',
    'SLL':    'rd = rs1 << rs2',
    'SRL':    'rd = rs1 >> rs2 (logical)',
    'BEQ':    'if rs1 == rs2: pc += immediate',
    'BNE':    'if rs1 != rs2: pc += immediate',
    'BLT':    'if rs1 < rs2 (signed): pc += immediate',
    'BGE':    'if rs1 >= rs2 (signed): pc += immediate',
    'LW':     'rd = mem32[rs1 + immediate]',
    'SW':     'mem32[rs1 + immediate] = rs2',
    'SB':     'mem8[rs1 + immediate] = rs2 & 0xFF',
    'LUI':    'rd = immediate (0x5000 or 0x6000)',
    'JAL':    'rd = pc + 4; pc += immediate',
    'EBREAK': 'halt: the task is complete',
}

REGISTERS = {'x0': 'always 0'} | {f'x{i}': '' for i in range(5, 16)}

_IMM_VALUES = sorted({
    -1, *range(9), 10, 16, 20, 25, 32, 42, 100, 200,
    *range(48, 123),            # ASCII '0'..'z' for display tasks
    *range(-64, 65, 4),         # memory offsets and branch/jump offsets
})
IMMEDIATES = {str(v): v for v in _IMM_VALUES} | {'0x5000': DATA_BASE, '0x6000': DISPLAY_BASE}
IMMEDIATE_CRITERIA = {
    label: (f'ASCII {chr(v)!r}' if 48 <= v <= 122 else '')
    for label, v in IMMEDIATES.items()
} | {'0x5000': 'data address', '0x6000': 'display address'}

# Encoders take (rd, rs1, rs2, imm) as ints; fields an opcode doesn't use are ignored.
_ENCODERS = {
    'ADDI':   lambda d, s1, s2, i: addi(d, s1, i),
    'ADD':    lambda d, s1, s2, i: add(d, s1, s2),
    'SUB':    lambda d, s1, s2, i: sub(d, s1, s2),
    'AND':    lambda d, s1, s2, i: and_(d, s1, s2),
    'OR':     lambda d, s1, s2, i: or_(d, s1, s2),
    'XOR':    lambda d, s1, s2, i: xor_(d, s1, s2),
    'SLL':    lambda d, s1, s2, i: sll(d, s1, s2),
    'SRL':    lambda d, s1, s2, i: r_type(0x33, d, 0b101, s1, s2, 0b0000000),
    'BEQ':    lambda d, s1, s2, i: beq(s1, s2, i),
    'BNE':    lambda d, s1, s2, i: bne(s1, s2, i),
    'BLT':    lambda d, s1, s2, i: blt(s1, s2, i),
    'BGE':    lambda d, s1, s2, i: bge(s1, s2, i),
    'LW':     lambda d, s1, s2, i: lw(d, s1, i),
    'SW':     lambda d, s1, s2, i: sw(s2, s1, i),
    'SB':     lambda d, s1, s2, i: sb(s2, s1, i),
    'LUI':    lambda d, s1, s2, i: lui(d, i >> 12),
    'JAL':    lambda d, s1, s2, i: jal(d, i),
    'EBREAK': lambda d, s1, s2, i: HALT_INSTR,  # our halt convention, not a real ebreak
}

_SYNTAX = {
    **{op: '{rd}, {rs1}, {rs2}' for op in ('ADD', 'SUB', 'AND', 'OR', 'XOR', 'SLL', 'SRL')},
    **{op: '{rs1}, {rs2}, {immediate}' for op in ('BEQ', 'BNE', 'BLT', 'BGE')},
    'ADDI': '{rd}, {rs1}, {immediate}',
    'LW':   '{rd}, {immediate}({rs1})',
    'SW':   '{rs2}, {immediate}({rs1})',
    'SB':   '{rs2}, {immediate}({rs1})',
    'LUI':  '{rd}, {immediate}',
    'JAL':  '{rd}, {immediate}',
    'EBREAK': '',
}


def assemble(opcode: str, rd: str, rs1: str, rs2: str, immediate: str) -> int:
    """Encode chosen labels as one RV32I word. Raises ValueError when the
    immediate doesn't fit the opcode."""
    i = IMMEDIATES[immediate]
    if opcode == 'LUI' and i & 0xFFF:
        raise ValueError(f'LUI immediate {immediate} is not a multiple of 0x1000')
    if opcode in ('BEQ', 'BNE', 'BLT', 'BGE', 'JAL') and i % 4:
        raise ValueError(f'{opcode} offset {immediate} is not a multiple of 4')
    if opcode in ('ADDI', 'LW', 'SW', 'SB') and not -2048 <= i < 2048:
        raise ValueError(f'{opcode} immediate {immediate} does not fit in 12 bits')
    return _ENCODERS[opcode](int(rd[1:]), int(rs1[1:]), int(rs2[1:]), i)


def disasm(opcode: str, rd: str, rs1: str, rs2: str, immediate: str) -> str:
    """Render chosen labels in the same vocabulary Jev picks from."""
    ops = _SYNTAX[opcode].format(rd=rd, rs1=rs1, rs2=rs2, immediate=immediate)
    return f'{opcode} {ops}'.rstrip()


# ── Questions + state ─────────────────────────────────────────────────

def build_questions() -> dict[str, Choice]:
    """One Choice per instruction field, all answered in the same call.

    Each question is answered without seeing the others' answers, so none
    offers an "x0/0 if unused" fallback — that default soaks up probability
    (every field picks it and the instruction becomes a no-op). Fields the
    chosen opcode doesn't use are ignored by ``assemble``.
    """
    return {
        'opcode': Choice(
            instructions='Given the task and CPU state, which instruction should execute next at PC?',
            criteria=OPCODES),
        'rd': Choice(
            instructions='Which register should the next instruction write its result to?',
            criteria={r: d for r, d in REGISTERS.items() if r != 'x0'}),
        'rs1': Choice(
            instructions='Which register is the first operand of the next instruction '
                         '(the base address for LW/SW/SB; x0 to read zero)?',
            criteria=REGISTERS),
        'rs2': Choice(
            instructions='Which register is the second operand of the next instruction '
                         '(the value to store for SW/SB; x0 to read zero)?',
            criteria=REGISTERS),
        'immediate': Choice(
            instructions='Which constant does the next instruction use: the ADDI constant, '
                         'the LW/SW/SB address offset, the branch/JAL byte offset, or the LUI value?',
            criteria=IMMEDIATE_CRITERIA),
    }


MACHINE_RULES = (
    'You drive an RV32I CPU one instruction at a time: each cycle you pick the next '
    'instruction, it executes at PC, and you see the new state. Nothing is pre-stored, '
    'so to repeat work keep picking instructions.\n'
    'Registers x5-x15 are free; x0 is always 0.\n'
    'Numeric result: store it as a word at 0x5000 (LUI a register to 0x5000 first).\n'
    'Text output: store one ASCII code per word at 0x6000, 0x6004, 0x6008, ...\n'
    "Compute with CPU instructions; don't load a precomputed final answer.\n"
    'Pick EBREAK once the task is complete.'
)
HISTORY_LEN = 4
MEM_WORDS = 8


def _fmt(v: int) -> str:
    return f'0x{v:X}' if v >= 0x1000 else str(v)


def state_to_text(task: str, registers: dict[int, int], memory: dict[int, list[int]],
                  pc: int, cycle: int, history: list[str]) -> str:
    """``registers``: {index: signed value}; ``memory``: {base: words};
    ``history``: most recent disassembled instructions, oldest first."""
    regs = ' '.join(f'x{i}={_fmt(v)}' for i, v in registers.items())
    data = ', '.join(str(w) for w in memory[DATA_BASE])
    display = ''.join(chr(w) if 32 <= w < 127 else '·' for w in memory[DISPLAY_BASE]).rstrip('\x00·')
    hist = '\n'.join(f'  {h}' for h in history) or '  (none yet)'
    return (f'{MACHINE_RULES}\n\n'
            f'Task: {task}\n'
            f'Registers: {regs}\n'
            f'PC: 0x{pc:X}\n'
            f'Cycle: {cycle}\n'
            f'Data @0x{DATA_BASE:X}: [{data}]\n'
            f'Display @0x{DISPLAY_BASE:X}: {display!r}\n'
            f'Last instructions:\n{hist}')


# ── Backends ──────────────────────────────────────────────────────────

DEFAULT_BASE_URL = 'http://localhost:11434/v1'   # Ollama
DEFAULT_LOCAL_MODEL = 'qwen2.5-coder:7b'
DEFAULT_JEV_MODEL = 'jev-latest'


class GrammarProvider(OpenAIProvider):
    """OpenAI-compatible provider that always sends the answer schema as a
    decoding grammar and decodes greedily.

    Local servers (Ollama, llama.cpp) use ``response_format`` only to
    constrain sampling and never show it to the model, so the adapter runs
    in prompted mode (schema + question text in the system prompt) while
    this provider still enforces the labels.
    """

    def request(self, messages, *, schema, structured) -> ProviderResult:
        with translating(self.translate_error):
            resp = self._client.chat.completions.create(
                model=self.model_name,
                messages=render_messages(messages),
                response_format={'type': 'json_schema', 'json_schema': {
                    'name': 'evaluation', 'schema': schema, 'strict': True}},
                temperature=0,
            )
        if resp.choices[0].finish_reason not in ('stop', None):
            raise TypeSafeError(f'completion did not finish: {resp.choices[0].finish_reason}')
        return ProviderResult(
            text=resp.choices[0].message.content or '',
            input_tokens=getattr(resp.usage, 'prompt_tokens', None),
            output_tokens=getattr(resp.usage, 'completion_tokens', None),
        )


def make_backend(backend: str, model: str | None, base_url: str, answer_mode: str):
    """Return ``(client, model)`` for ``client.system_one(..., model=model)``."""
    if backend == 'auto':
        backend = 'jev' if os.environ.get(API_KEY_ENV) else 'adapter'
    if backend == 'jev':
        return TypeSafeClient(), model or DEFAULT_JEV_MODEL
    client = SystemOneAdapterClient(
        structured_outputs=False, llm_answer_mode=answer_mode,
        normalize_probabilities=True, n_retry_malformed_structure=1)
    provider = GrammarProvider(model or DEFAULT_LOCAL_MODEL, base_url=base_url,
                               api_key=os.environ.get('OPENAI_API_KEY') or 'local')
    return client, provider


# ── Grounded loop ─────────────────────────────────────────────────────

class JevCPU:
    """Unicorn RV32I driven by one ``system_one`` decision per cycle."""

    def __init__(self, client, model, two_stage: bool = False):
        self.client, self.model = client, model
        self.two_stage = two_stage
        self.questions = build_questions()
        self.cpu = Rv32i()
        self.trace: list[dict] = []

    def reset(self, seed_memcpy: bool = True):
        """Same initial machine as ``run_grounded``: code region pre-filled
        with HALT, memcpy source seeded with 1..8."""
        self.cpu = Rv32i()
        self.cpu.uc.mem_write(PROGRAM_START, HALT_INSTR.to_bytes(4, 'little')
                              * ((DATA_BASE - PROGRAM_START) // 4))
        if seed_memcpy:
            seed = b''.join(int(i).to_bytes(4, 'little') for i in range(1, 9))
            self.cpu.uc.mem_write(DATA_BASE + SRC_OFFSET, seed)
        self.trace = []

    def state(self, task: str, cycle: int) -> str:
        cpu = self.cpu
        memory = {base: [cpu.mem_word(base + 4*i) for i in range(MEM_WORDS)]
                  for base in (DATA_BASE, DISPLAY_BASE)}
        history = [f'0x{t["pc"]:X}: {t["asm"]}' for t in self.trace[-HISTORY_LEN:]]
        return state_to_text(task, {i: cpu.reg_s(i) for i in range(5, 16)},
                             memory, cpu.pc, cycle, history)

    def decide(self, state: str) -> tuple[dict, list[dict]]:
        """Answer the field questions for ``state``; returns ``(answers,
        usages)``. Two-stage mode picks the opcode first, then asks for the
        operands with that opcode added to the state, so they can't
        contradict it."""
        if not self.two_stage:
            resp = self.client.system_one(state, self.questions, model=self.model)
            return resp.answers, [resp.usage.model_dump(mode='json')]
        first = self.client.system_one(state, {'opcode': self.questions['opcode']},
                                       model=self.model)
        op = first.answers['opcode'].choice
        operands = {q: v for q, v in self.questions.items() if q != 'opcode'}
        rest = self.client.system_one(f'{state}\nNext instruction: {op} ({OPCODES[op]})',
                                      operands, model=self.model)
        return ({**first.answers, **rest.answers},
                [r.usage.model_dump(mode='json') for r in (first, rest)])

    def run(self, task: str, max_cycles: int = 200, verbose: bool = False
            ) -> tuple[Rv32i, list[int], bool, str]:
        """Drive one session for ``task``. Returns ``(cpu, emitted_words,
        halted, err_msg)`` like ``run_grounded``; per-cycle details land in
        ``self.trace``."""
        self.reset()
        emitted: list[int] = []
        halted = False
        err = ''
        for cycle in range(max_cycles):
            pc = self.cpu.pc
            t0 = time.perf_counter()
            try:
                answers, usage = self.decide(self.state(task, cycle))
            except TypeSafeError as e_:
                err = f'decide at pc=0x{pc:X}: {e_}'; break
            fields = {q: answers[q].choice for q in self.questions}
            step = {
                'cycle': cycle, 'pc': pc, 'fields': fields, 'asm': disasm(**fields),
                'confidence': {q: round(answers[q].confidence, 3) for q in self.questions},
                'latency': round(time.perf_counter() - t0, 3),
                'usage': usage,
            }
            self.trace.append(step)
            if verbose:
                conf = min(step['confidence'].values())
                print(f'  cyc {cycle:3d}  pc=0x{pc:04X}  {step["asm"]:<24} '
                      f'{step["latency"]:5.2f}s  min-conf={conf:.2f}', flush=True)
            try:
                instr_w = assemble(**fields)
            except ValueError as e_:
                err = f'{step["asm"]} at pc=0x{pc:X}: {e_}'; break
            step['word'] = f'{instr_w:08X}'
            emitted.append(instr_w)
            try:
                self.cpu.uc.mem_write(pc, instr_w.to_bytes(4, 'little'))
                self.cpu.uc.ctl_remove_cache(pc, pc + 4)
            except Exception as e_:
                err = f'write at pc=0x{pc:X}: {e_}'; break
            if instr_w == HALT_INSTR:
                halted = True; break
            try:
                self.cpu.step()
            except Exception as e_:
                err = f'step at pc=0x{pc:X}: {e_}'; break
        return self.cpu, emitted, halted, err


# ── Eval ──────────────────────────────────────────────────────────────
# Prompts match eval.py so results line up with the trained checkpoint.

TASKS = [
    ('say hi',       'say hi',                                'disp', 'hi'),
    ('multiply 7*8', 'multiply 7 and 8 and store the result', 'mem',  56),
    ('factorial 5',  'compute 5 factorial and store it',      'mem',  120),
]


def main():
    ap = argparse.ArgumentParser(
        description='Reflex with Jev (or a system-one-adapter LLM) as the '
        'per-cycle decision engine. Zero training.')
    ap.add_argument('--backend', choices=['auto', 'jev', 'adapter'], default='auto',
                    help=f'auto = jev if {API_KEY_ENV} is set, else adapter.')
    ap.add_argument('--model', default=None,
                    help=f'Default: {DEFAULT_JEV_MODEL} (jev) / {DEFAULT_LOCAL_MODEL} (adapter).')
    ap.add_argument('--base-url', default=DEFAULT_BASE_URL,
                    help='OpenAI-compatible endpoint for the adapter backend.')
    ap.add_argument('--answer-mode', choices=['discrete', 'probabilities'], default='discrete',
                    help='Adapter only. probabilities asks the LLM for a full distribution '
                    'per question (~130 numbers for immediate) — slow on local models.')
    ap.add_argument('--two-stage', action='store_true',
                    help='Pick the opcode in one call, then the operands in a second call '
                    'conditioned on it (questions in one call can\'t see each other).')
    ap.add_argument('--tasks', nargs='+', choices=[t[0] for t in TASKS],
                    default=[t[0] for t in TASKS])
    ap.add_argument('--max-cycles', type=int, default=200)
    ap.add_argument('--out', default='jev_results.json')
    args = ap.parse_args()

    client, model = make_backend(args.backend, args.model, args.base_url, args.answer_mode)
    model_name = model if isinstance(model, str) else model.model_name
    print(f'backend: {type(client).__name__}  model: {model_name}  two-stage: {args.two_stage}')
    engine = JevCPU(client, model, two_stage=args.two_stage)

    rows = []
    for tag, prompt, kind, expected in TASKS:
        if tag not in args.tasks:
            continue
        print(f'\n=== {tag}: {prompt!r} ===')
        t0 = time.time()
        cpu, emitted, halted, err = engine.run(prompt, args.max_cycles, verbose=True)
        ok, msg = check(cpu, kind, expected)
        pass_ = ok and halted and not err
        # A 'mem' pass that loaded the answer as an ADDI immediate didn't compute it.
        folded = kind == 'mem' and any(
            t['fields']['opcode'] == 'ADDI' and IMMEDIATES[t['fields']['immediate']] == expected
            for t in engine.trace)
        lat = [t['latency'] for t in engine.trace]
        mark = '✓' if pass_ else '✗'
        tail = f'  err={err}' if err else ''
        print(f'{mark} {tag:<14} ops={len(emitted):>4} halt={str(halted):<5} {msg} '
              f'want={expected!r} folded={folded} '
              f'{sum(lat)/max(len(lat), 1):.2f}s/cycle{tail}')
        rows.append({
            'tag': tag, 'prompt': prompt, 'expected': expected, 'result': msg,
            'pass': pass_, 'ops': len(emitted), 'halted': halted, 'err': err,
            'folded': folded, 'wall_seconds': round(time.time() - t0, 1),
            'trace': engine.trace,
        })

    print('\n=== SUMMARY ===')
    for r in rows:
        print(f'  {"✓" if r["pass"] else "✗"} {r["tag"]:<14} ops={r["ops"]:>4} '
              f'{r["result"]} folded={r["folded"]} {r["wall_seconds"]}s')
    print(f'  {sum(r["pass"] for r in rows)}/{len(rows)} passed')
    Path(args.out).write_text(json.dumps(
        {'backend': type(client).__name__, 'model': model_name,
         'two_stage': args.two_stage, 'rows': rows}, indent=2))
    print(f'\nresults → {args.out}')


if __name__ == '__main__':
    main()
