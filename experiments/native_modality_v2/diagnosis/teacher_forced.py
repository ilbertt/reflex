"""Replay v1 validation reference prefixes through the exported v1 program heads."""
import argparse
from collections import Counter, defaultdict
import gc
import json
from pathlib import Path
import re
import sys

from fields import V1, field, first_difference
from grammar import Grammar
from evaluate import read_corpus, panel


def asm_fields(text, offsets):
    """Label BPE pieces by their visible lexical role. Keep mixed-role pieces explicit."""
    from convert import REGISTERS, BRANCHES
    labels = ["syntax"] * len(text)
    position = 0
    for line in text.splitlines(keepends=True):
        mnemonic = None
        for token in re.finditer(r"0x[0-9a-fA-F]+|[a-zA-Z_][\w]*|\d+", line):
            name = token.group().lower()
            if line[token.end():].lstrip().startswith(":"):
                role = "block_definition"
            elif mnemonic is None:
                mnemonic, role = name, "operation"
            elif name in REGISTERS or name == "cl":
                role = "register"
            elif mnemonic in BRANCHES:
                role = "branch_reference"
            elif name in ("qword", "byte", "dword"):
                role = "memory_width"
            else:
                role = "number"
            labels[position+token.start():position+token.end()] = [role] * len(token.group())
        position += len(line)
    result = []
    for start, end in offsets:
        roles = {labels[i] for i in range(start, end) if not text[i].isspace()}
        result.append("syntax" if not roles else next(iter(roles)) if len(roles)==1 else "mixed")
    return result


def score(engine, row):
    import torch
    from torch.nn import functional as F
    ids, labels = engine.training_example(row)
    positions = [i for i, t in enumerate(labels) if t != -100]
    ids = torch.tensor([ids], device=engine.device)
    input_rows, output_rows = engine._inference_rows or (None, None)
    with torch.inference_mode():
        hidden = engine.lm.model(inputs_embeds=engine._embed(ids,input_rows),
                                 use_cache=False).last_hidden_state[0, positions]
        gold = [labels[i] for i in positions]
        if engine.native:
            logits = F.linear(hidden, output_rows, engine.native.bias.to(hidden.dtype)).float()
            guesses = logits.argmax(-1).tolist()
            constrained = []
            grammar = Grammar()
            for i, word in enumerate(gold[:-1]):
                options = grammar.allowed()
                constrained.append(options[logits[i, options].argmax().item()])
                grammar.push(word)
            categories = [field(row["native"], i) for i in range(len(row["native"]))]
            losses = F.cross_entropy(logits, torch.tensor(gold,device=engine.device), reduction="none").tolist()
        else:
            guesses, losses = [], []
            for i, chunk in enumerate(hidden.split(32)):
                logits = engine.lm.get_output_embeddings()(chunk).float()
                guesses.extend(logits.argmax(-1).tolist())
                labels_chunk = torch.tensor(gold[32*i:32*i+len(chunk)], device=engine.device)
                losses.extend(F.cross_entropy(logits, labels_chunk, reduction="none").tolist())
            tokens = engine.tokenizer(row["assembly"], add_special_tokens=False, return_offsets_mapping=True)
            if tokens["input_ids"] != gold[:-1]:
                raise ValueError("assembly token alignment differs")
            categories = asm_fields(row["assembly"], tokens["offset_mapping"])
            constrained = None
    return dict(id=row["id"], family=row["family"], gold=gold, raw=guesses,
                constrained=constrained, fields=categories+["eos"], nll=losses)


def summarize(rows, key):
    fields = defaultdict(Counter)
    first = Counter()
    for row in rows:
        guesses = row[key]
        gold = row["gold"][:len(guesses)]
        for expected, guessed, label, loss in zip(gold, guesses, row["fields"], row["nll"]):
            fields[label]["n"] += 1
            fields[label]["correct"] += int(expected == guessed)
            fields[label]["raw_nll_sum"] += loss
        pos = first_difference(gold, guesses)
        first["exact" if pos is None else row["fields"][pos]] += 1
    return dict(fields=fields, first_error=first)


def main():
    from modeling import load_for_inference
    import torch
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backbone", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--arm", choices=("native","assembly"), nargs="+", default=["native","assembly"])
    p.add_argument("--adapter", type=Path, help="Override shipped v1 adapter for a single arm")
    p.add_argument("--corpus", type=Path, default=V1/"dataset/verified.jsonl")
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    if a.adapter and len(a.arm) != 1:
        p.error("--adapter requires one arm")
    a.out.mkdir(parents=True, exist_ok=True)
    tasks = panel(read_corpus(a.corpus), "validation", a.limit)
    if not tasks:
        raise ValueError("no validation examples")
    for arm in a.arm:
        engine = load_for_inference(a.backbone, a.adapter or V1/f"adapters/{arm}.safetensors", arm)
        rows = [score(engine, row) for row in tasks]
        stats = {"raw":summarize(rows, "raw")}
        if arm == "native":
            stats["grammar"] = summarize(rows, "constrained")
        (a.out/f"{arm}.json").write_text(json.dumps(stats,indent=2)+"\n")
        (a.out/f"{arm}.jsonl").write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in rows))
        print(arm, len(rows), "validation rows", flush=True)
        del engine
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
