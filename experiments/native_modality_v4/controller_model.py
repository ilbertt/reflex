"""A compact recurrent action policy with a learned pointer into discovered objects."""
import json
from pathlib import Path

import torch
from torch import nn
from safetensors.torch import load_file, save_file

from .controller_codec import (EMPTY, OBJECT_WIDTH, OBS_WIDTH, REQUEST_WIDTH, SLOTS,
                               VOCAB, WIDTH, StorageAssembly, word)


class Controller(nn.Module):
    def __init__(self, hidden=96):
        super().__init__()
        self.hidden = hidden
        self.language = nn.Sequential(nn.Linear(REQUEST_WIDTH, hidden), nn.Tanh())
        self.receipt = nn.Linear(OBS_WIDTH, 24, bias=False)
        self.field_embedding = nn.ModuleList(nn.Embedding(VOCAB, 16) for _ in range(WIDTH))
        lexical_size = len(StorageAssembly().words)
        self.lexical_embedding = nn.Embedding(lexical_size, 16 * WIDTH)
        self.recurrent = nn.GRU(hidden + 24 + 16 * WIDTH, hidden, batch_first=True)
        self.verb = nn.Linear(hidden, VOCAB)
        self.parameter = nn.Linear(hidden + 16, VOCAB)
        self.operand = nn.Linear(hidden + 32, VOCAB)
        self.assembly = nn.Linear(hidden, lexical_size)
        self.query = nn.Linear(hidden, 32)
        self.key = nn.Sequential(nn.Linear(OBJECT_WIDTH, 48, bias=False), nn.Tanh(),
                                 nn.Linear(48, 32, bias=False))

    def state(self, context, previous, receipts, hidden, lexical):
        if lexical:
            embedded = self.lexical_embedding(previous[..., 0])
        else:
            embedded = torch.cat([layer(previous[..., i]) for i, layer in enumerate(self.field_embedding)], -1)
        context_t = context[:, None, :].expand(-1, previous.shape[1], -1)
        inp = torch.cat((context_t, embedded, self.receipt(receipts)), -1)
        return self.recurrent(inp, hidden)

    def heads(self, features, objects, targets=None):
        verb = self.verb(features)
        choice = targets[..., 0] if targets is not None else verb.argmax(-1)
        first = self.field_embedding[0](choice)
        parameter = self.parameter(torch.cat((features, first), -1))
        which = targets[..., 1] if targets is not None else parameter.argmax(-1)
        second = self.field_embedding[1](which)
        operand = self.operand(torch.cat((features, first, second), -1))
        # A visible CALL uses a content-based pointer. Other commands, including
        # program SAVE, still predict ordinary ABI fields. Missing handles can
        # fail execution, providing a useful deployment outcome.
        use_pointer = (choice == word(4)) & (which == word(7)) & objects.any(-1).any(-1)
        pointer = (self.key(objects) * self.query(features).unsqueeze(-2)).sum(-1)
        pointer = pointer.masked_fill(~objects.any(-1), -1.e4)
        start, end = word(1), word(SLOTS) + 1
        choices = torch.full_like(operand, -1.e4)
        choices[..., start:end] = pointer
        operand = torch.where(use_pointer.unsqueeze(-1), choices, operand)
        return verb, parameter, operand

    def loss(self, context, previous, receipts, objects, targets, lexical):
        h, _ = self.state(context, previous, receipts, None, lexical)
        nll = nn.functional.cross_entropy
        if lexical:
            return nll(self.assembly(h).flatten(0, 1), targets[..., 0].flatten(), ignore_index=0)
        heads = self.heads(h, objects, targets)
        return sum(nll(out.flatten(0, 1), targets[..., i].flatten(), ignore_index=0)
                   for i, out in enumerate(heads)) / WIDTH

    def save(self, path, config):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        save_file({k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}, str(path),
                  metadata={"format": "reflex-v4-controller-1", "config": json.dumps(config, sort_keys=True)})

    @classmethod
    def load(cls, path, device="cpu"):
        from safetensors import safe_open
        with safe_open(str(path), framework="pt") as f:
            metadata = f.metadata()
        if metadata["format"] != "reflex-v4-controller-1":
            raise ValueError("unexpected adapter format")
        config = json.loads(metadata["config"])
        policy = cls(config["hidden"])
        policy.load_state_dict(load_file(str(path)))
        return policy.to(device).eval(), config
