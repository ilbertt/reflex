"""Training-only mixed representations. The deployed model uses the v1 numerical path."""
import re
import sys
from pathlib import Path

V1 = Path(__file__).resolve().parents[1] / "native_modality_v1"
sys.path.insert(0, str(V1))
from modeling import _pad, wire
from convert import ALIASES, REGISTERS

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def stage_at(step):
    if step <= 10:
        return "source"
    if step <= 30:
        return "operations"
    if step <= 60:
        return "registers"
    return "native"


def scaffold(source, stage):
    """Replace original lexical spans; keep labels, memory expressions and constants intact."""
    if stage == "source":
        return [source]
    if stage not in ("operations", "registers"):
        raise ValueError(stage)
    parts = []
    end = 0
    for line in re.finditer(r"[^\n]+", source):
        # Labels may share a line with an instruction.
        instruction = re.match(r"\s*(?:[\w]+:\s*)?([a-z][a-z0-9]*)\b(?!:)", line[0], re.I)
        if not instruction:
            continue
        name = instruction[1].lower()
        op = wire.OPS.get(ALIASES.get(name, name))
        if name == "int" and line[0][instruction.end():].strip() == "0x80":
            op = wire.OPS["yield"]
        spans = []
        if op is not None:
            spans.append((*instruction.span(1), op))
        if stage == "registers":
            for operand in re.finditer(r"(?:^|,)\s*([a-z][a-z0-9]*)\s*(?=,|$)", line[0][instruction.end():], re.I):
                reg = REGISTERS.get(operand[1].lower())
                if reg:
                    size, idx = reg
                    spans.append((instruction.end()+operand.start(1), instruction.end()+operand.end(1),
                                  (wire.REG32 if size == 32 else wire.REG64) + idx))
        for start, stop, word in spans:
            start += line.start()
            stop += line.start()
            parts.extend((source[end:start], word))
            end = stop
    parts.append(source[end:])
    return [p for p in parts if p != ""]


def mixed_example(engine, row, stage):
    prefix = engine.prompt_ids(row["prompt"])
    targets = []
    for part in scaffold(row["assembly"], stage):
        if isinstance(part, int):
            targets.append(engine.vocab + part)
        else:
            targets.extend(engine.tokenizer.encode(part, add_special_tokens=False))
    targets.append(engine.language_eos)
    return prefix + targets[:-1], [-100]*(len(prefix)-1) + targets


def mixed_loss(engine, examples):
    """Each training label is scored by its channel head; no mixed-stage generation."""
    ids, mask = _pad([e[0] for e in examples], engine.pad, engine.device)
    labels, _ = _pad([e[1] for e in examples], -100, engine.device)
    inputs, outputs = engine.native.weights()
    hidden = engine.lm.model(inputs_embeds=engine._embed(ids, inputs), attention_mask=mask,
                             use_cache=False).last_hidden_state
    text = (labels >= 0) & (labels < engine.vocab)
    native = labels >= engine.vocab
    def text_sum(h, y):
        return F.cross_entropy(engine.lm.get_output_embeddings()(h).float(), y, reduction="sum")
    terms = [checkpoint(text_sum, h, y, use_reentrant=False)
             for h, y in zip(hidden[text].split(128), labels[text].split(128)) if len(y)]
    if native.any():
        logits = F.linear(hidden[native], outputs, engine.native.bias.to(hidden.dtype))
        terms.append(F.cross_entropy(logits.float(), labels[native] - engine.vocab, reduction="sum"))
    count = int((labels >= 0).sum())
    return torch.stack(terms).sum() / count, count
