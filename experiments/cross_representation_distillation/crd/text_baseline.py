"""Model F: Qwen text-to-NCM-assembly, assembled and run in the same VM.

Text generation is confined to this baseline. A–E never import or call it.
"""
from __future__ import annotations

import argparse
import json
import re
import resource
import time
from pathlib import Path

import numpy as np
import torch

from ncm.programs import Scenario, load_split
from ncm.vm import Action, MEM_BASE, VMFault
from .backbone import load_backbone, MODEL_ID
from .tasks import prompt_variant, task_prompt

ISA = """Output only a complete NCM assembly program, with no explanation.
NCM is a custom 16-register machine, not x86 or RISC-V. Available forms:
CONST v0, 5
ADD v1, v2, v3
SUB v1, v2, v3
AND v1, v2, v3
OR v1, v2, v3
XOR v1, v2, v3
SHL v1, v2, v3
SHR v1, v2, v3
EQ v1, v2, v3
LT v1, v2, v3
LOAD v1, v2
STORE v1, v2
LABEL loop
BRANCH v3, loop
HALT
CONST takes a signed integer in [-2048,2047]. LOAD v1,v2 loads from the byte
address in v2. STORE v1,v2 stores the value in v2 at the address in v1.
BRANCH jumps to its label when its condition register is nonzero. Labels are
written LABEL name before use and referenced by name. Use only v0 through v15.
Memory is aligned uint32 at 0x5000..0x50fc. SHR is logical, LT is signed, and
arithmetic wraps to uint32. Every program must end with HALT. Do not invent
high-level instructions or use any syntax not shown here.
"""
REG = re.compile(r"^[vr]([0-9]+)$", re.I)


def _register(value: str) -> int:
    match = REG.match(value.strip())
    if not match or not 0 <= int(match.group(1)) < 16:
        raise ValueError(f"invalid register {value!r}")
    return int(match.group(1))


def _integer(value: str) -> int:
    return int(value.strip().replace("_", ""), 0)


def assemble(text: str) -> list[Action]:
    """Strictly translate the documented text DSL into executable actions."""
    fences = re.findall(r"```(?:[a-zA-Z0-9_+-]+)?\s*(.*?)```", text, flags=re.S)
    source = max(fences, key=len) if fences else text
    instructions = []
    labels = {}
    for raw in source.splitlines():
        line = raw.strip()
        if not line or line.startswith(("#", ";", "//")):
            continue
        line = re.split(r"\s*(?://|#|;)\s*", line, maxsplit=1)[0].strip()
        label = re.match(r"^(?:LABEL\s+)?([A-Za-z_][\w]*)\s*:?$", line, re.I)
        if label and (line.upper().startswith("LABEL ") or line.endswith(":")):
            name = label.group(1)
            if name in labels: raise ValueError(f"duplicate label {name}")
            labels[name] = len(instructions)
            continue
        parts = re.split(r"[\s,]+", line)
        if not parts or parts[0].upper() not in {
            "CONST", "ADD", "SUB", "AND", "OR", "XOR", "SHL", "SHR", "EQ", "LT",
            "LOAD", "STORE", "BRANCH", "HALT"}:
            # Prose outside a code fence is ignored; prose inside a claimed code
            # block is rejected to avoid silently compiling a partial program.
            if fences: raise ValueError(f"unrecognized assembly line: {line}")
            continue
        op = parts[0].upper(); args = parts[1:]
        if op == "HALT":
            if args: raise ValueError("HALT takes no arguments")
            instructions.append((op, [])); continue
        if op == "CONST":
            if len(args) != 2: raise ValueError(line)
            instructions.append((op, [_register(args[0]), _integer(args[1])])); continue
        if op in {"ADD", "SUB", "AND", "OR", "XOR", "SHL", "SHR", "EQ", "LT"}:
            if len(args) != 3: raise ValueError(line)
            instructions.append((op, [_register(x) for x in args])); continue
        if op in {"LOAD", "STORE", "BRANCH"}:
            if len(args) != 2: raise ValueError(line)
            instructions.append((op, [_register(args[0]), args[1] if op == "BRANCH" else _register(args[1])])); continue
    resolved = []
    for op, args in instructions:
        if op == "CONST": resolved.append(Action(op, dst=args[0], imm=args[1]))
        elif op in {"ADD", "SUB", "AND", "OR", "XOR", "SHL", "SHR", "EQ", "LT"}:
            resolved.append(Action(op, dst=args[0], src1=args[1], src2=args[2]))
        elif op == "LOAD": resolved.append(Action(op, dst=args[0], src1=args[1]))
        elif op == "STORE": resolved.append(Action(op, src1=args[0], src2=args[1]))
        elif op == "BRANCH":
            if args[1] not in labels: raise ValueError(f"undefined label {args[1]}")
            index = len(resolved)
            resolved.append(Action(op, src1=args[0], imm=labels[args[1]] - index))
        else: resolved.append(Action("HALT"))
    if not resolved or resolved[-1].op != "HALT":
        raise ValueError("program must end in HALT")
    if len(resolved) > 256: raise ValueError("program exceeds action memory")
    return resolved


def assembly_prompt(scenario: Scenario) -> str:
    return (task_prompt(scenario, prompt_variant(scenario)) +
            "\n\nWrite the NCM program now. Return only one assembly code block; do not repeat the ISA documentation.")


ASSEMBLY_SYSTEM = ISA + ("\nExample task: add the words in v14 and v13 and write to v12.\n"
                         "Example output:\n```assembly\nADD v12, v14, v13\nHALT\n```\n"
                         "The example is only for syntax. Solve each user's actual task, not the example.")


def cohort(data: str, test_per_family: int = 2, ood_per_group: int = 9) -> list[Scenario]:
    test = load_split(data, "test")
    counts = {}
    selected = []
    for scenario in test:
        family = "+".join(scenario.components)
        if counts.get(family, 0) < test_per_family:
            selected.append(scenario); counts[family] = counts.get(family, 0) + 1
    groups = {}
    for scenario in load_split(data, "ood"):
        group = scenario.ood_group
        if groups.get(group, 0) < ood_per_group:
            selected.append(scenario); groups[group] = groups.get(group, 0) + 1
    return selected


@torch.no_grad()
def run_baseline(model_id: str, data: str, out: str, device: str = "mps",
                 max_new_tokens: int = 384, test_per_family: int = 2,
                 ood_per_group: int = 9, resume: bool = True):
    scenarios = cohort(data, test_per_family, ood_per_group)
    path = Path(out); path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    if resume and path.exists():
        previous = json.loads(path.read_text())
        rows = previous.get("rows", [])
    done = {r["scenario_id"] for r in rows}
    model, tokenizer = load_backbone(model_id, device)
    for index, scenario in enumerate(scenarios):
        if scenario.scenario_id in done: continue
        prompt = tokenizer.apply_chat_template(
            [{"role": "system", "content": "You write correct low-level NCM assembly, not x86.\n" + ASSEMBLY_SYSTEM},
             {"role": "user", "content": assembly_prompt(scenario)}],
            tokenize=False, add_generation_prompt=True)
        encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
        started = time.perf_counter()
        generated = model.generate(**encoded, max_new_tokens=max_new_tokens, do_sample=False,
                                   use_cache=True, pad_token_id=tokenizer.eos_token_id)
        if device == "mps": torch.mps.synchronize()
        elapsed = time.perf_counter() - started
        new_tokens = int(generated.shape[1] - encoded.input_ids.shape[1])
        text = tokenizer.decode(generated[0, encoded.input_ids.shape[1]:], skip_special_tokens=True)
        row = {"scenario_id": scenario.scenario_id, "split": scenario.split,
               "ood_group": scenario.ood_group, "components": scenario.components,
               "reference_steps": scenario.reference_steps, "prompt_tokens": int(encoded.input_ids.shape[1]),
               "generated_tokens": new_tokens, "generation_seconds": elapsed,
               "prefill_forward_passes": 1, "cached_token_forward_passes": max(0, new_tokens - 1),
               "raw_output": text}
        try:
            program = assemble(text)
            row["compiled"] = True; row["program"] = [a.to_dict() for a in program]
            machine = scenario.initial_machine()
            try:
                machine.run(program, max_steps=256)
            except VMFault as exc:
                row["execution_error"] = str(exc)
            row["halted"] = machine.halted; row["steps"] = machine.steps
            row["success"] = scenario.verify(machine)
        except Exception as exc:
            row.update({"compiled": False, "success": False, "halted": False, "steps": 0,
                        "compile_error": f"{type(exc).__name__}: {exc}"})
        rows.append(row)
        interim = {"model_id": model_id, "device": device, "max_new_tokens": max_new_tokens,
                   "decoding": "greedy", "rows": rows}
        path.write_text(json.dumps(interim, indent=2) + "\n")
        print(f"{len(rows)}/{len(scenarios)} {scenario.scenario_id} success={row['success']} "
              f"compiled={row['compiled']} tokens={new_tokens} seconds={elapsed:.2f}", flush=True)
    summary = summarize_text(rows)
    result = {"model_id": model_id, "device": device, "max_new_tokens": max_new_tokens,
              "decoding": "greedy", "cohort_size": len(scenarios), "summary": summary,
              "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2,
              "rows": rows}
    path.write_text(json.dumps(result, indent=2) + "\n")
    return result


def summarize_text(rows: list[dict]) -> dict:
    from collections import Counter
    groups = {}
    for group in sorted({r["ood_group"] or r["split"] for r in rows}):
        selected = [r for r in rows if (r["ood_group"] or r["split"]) == group]
        groups[group] = {"scenarios": len(selected),
                         "success": float(np.mean([r["success"] for r in selected])),
                         "compile_rate": float(np.mean([r["compiled"] for r in selected]))}
    families = {}
    for family in sorted({"+".join(r["components"]) for r in rows}):
        selected = [r for r in rows if "+".join(r["components"]) == family]
        families[family] = {"scenarios": len(selected),
                            "success": float(np.mean([r["success"] for r in selected])),
                            "compile_rate": float(np.mean([r["compiled"] for r in selected]))}
    compile_errors = Counter((r.get("compile_error", "unknown").split(":", 1)[-1].strip()
                              for r in rows if not r["compiled"]))
    return {"scenarios": len(rows), "task_success": float(np.mean([r["success"] for r in rows])),
            "compile_rate": float(np.mean([r["compiled"] for r in rows])),
            "premature_termination_rate": float(np.mean([r["compiled"] and r["halted"] and not r["success"] for r in rows])),
            "execution_faults": sum(bool(r.get("execution_error")) for r in rows),
            "compile_errors": dict(compile_errors),
            "mean_generation_seconds": float(np.mean([r["generation_seconds"] for r in rows])),
            "mean_generated_tokens": float(np.mean([r["generated_tokens"] for r in rows])),
            "mean_backbone_forward_passes": float(np.mean([1 + r["cached_token_forward_passes"] for r in rows])),
            "mean_actions_success": float(np.mean([r["steps"] for r in rows if r["success"]])) if any(r["success"] for r in rows) else None,
            "groups": groups, "families": families}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--data", default="experiments/cross_representation_distillation/results/data")
    parser.add_argument("--out", default="experiments/cross_representation_distillation/results/text_to_code.json")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--test-per-family", type=int, default=2)
    parser.add_argument("--ood-per-group", type=int, default=9)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()
    result = run_baseline(args.model, args.data, args.out, args.device,
                          args.max_new_tokens, args.test_per_family,
                          args.ood_per_group, not args.no_resume)
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__": main()
