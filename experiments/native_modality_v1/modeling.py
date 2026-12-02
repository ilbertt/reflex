"""Frozen pretrained LM with attention LoRA and an optional numerical RABI channel."""
from dataclasses import asdict, dataclass
import inspect
import json
import math
from pathlib import Path
import sys
import time

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "native_computational_abi"))
import wire

# These three channel controls are model-side only. None can reach the ABI decoder.
BEGIN, PAD, EOS = range(wire.VOCAB_SIZE, wire.VOCAB_SIZE + 3)
ROWS = EOS + 1
SYSTEM = ("You are Zero-App OS codegen. Construct the requested application for the 160x120 one-frame ABI. "
          "r15=framebuffer at 0x20400000, r14=640-byte stride, r13d=input bits 1 left, 2 right, "
          "4 up, 8 down, 16 action; r12d=ticks in ms. Persistent 64 KiB arena at 0x10100000. "
          "Return frame status 0 to present or 1 to exit.")


def format_prompt(prompt, arm="assembly"):
    mode = "Emit only compact x86-64 uasm." if arm == "assembly" else "Enter native computational output mode."
    return SYSTEM + "\n" + mode + "\n\nTask: " + prompt + "\n\n"


@dataclass
class Settings:
    arm: str
    init: str = "semantic"
    rank: int = 8
    alpha: int = 16
    row_rank: int = 16
    seed: int = 42


class LowRankLinear(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base
        self.scale = alpha / rank
        self.a = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device))
        self.b = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))

    def forward(self, x):
        delta = F.linear(F.linear(x, self.a.to(x.dtype)), self.b.to(x.dtype))
        return self.base(x) + delta * self.scale

    def merged(self):
        with torch.no_grad():
            self.base.weight.add_((self.b @ self.a * self.scale).to(self.base.weight.dtype))
        return self.base


def semantic_spelling(symbol):
    """Used once to seed numerical parameter rows. Generation never calls this function."""
    r32 = "eax ecx edx ebx esp ebp esi edi r8d r9d r10d r11d r12d r13d r14d r15d".split()
    r64 = "rax rcx rdx rbx rsp rbp rsi rdi r8 r9 r10 r11 r12 r13 r14 r15".split()
    if 1 <= symbol <= len(wire.NAMES):
        return "int" if symbol == wire.OPS["yield"] else wire.NAMES[symbol - 1]
    direct = {wire.BLOCK: "label:", wire.COMMIT: "end", wire.MEM32: "dword [", wire.MEM64: "qword [",
              wire.MEM8: "byte [", wire.IMM: ",", wire.CL: "cl", wire.NONE: "]",
              wire.REGION + 1: "0x10100000", wire.REGION + 2: "0x20400000", wire.REGION + 3: "0x10000000",
              BEGIN: "uasm", PAD: "padding", EOS: "end"}
    if symbol in direct:
        return direct[symbol]
    for base, names in ((wire.REG32, r32), (wire.REG64, r64), (wire.BASE, r64), (wire.INDEX, r64)):
        if base <= symbol < base + 16:
            return names[symbol - base]
    if wire.SCALE <= symbol < wire.SCALE + 4:
        return str(1 << (symbol - wire.SCALE))
    if wire.LAST <= symbol < wire.MORE:
        n = symbol - wire.LAST
        return str((n >> 1) ^ -(n & 1))
    if wire.MORE <= symbol < wire.MORE + 128:
        return str(symbol - wire.MORE) + "+"
    if wire.HANDLE < symbol <= wire.HANDLE + wire.MAX_BLOCK:
        return "label" + str(symbol - wire.HANDLE)
    return None


ANCHOR_NAMES = ("anchor.inputs", "anchor.outputs")


def validate_anchors(anchors, spec):
    if (spec["settings"]["arm"] != "native" or set(anchors) != set(ANCHOR_NAMES)
            or any(t.dtype != torch.bfloat16 or tuple(t.shape) != (ROWS, spec["hidden_size"])
                   for t in anchors.values())):
        raise ValueError("invalid native anchor keys, dtype or shape")


def initial_anchors(emb, out, tok, cfg):
    hidden = emb.shape[1]
    gen = torch.Generator(device="cpu").manual_seed(cfg.seed)
    # Match initialization scale of each pretrained matrix (samples avoid a full FP32 copy).
    def random_anchor(matrix):
        scale = matrix[:256].float().std().item()
        return (torch.randn(ROWS, hidden, generator=gen) * scale).to(matrix)
    anchors = [random_anchor(emb), random_anchor(out)]
    if cfg.init == "semantic":
        # Average pretrained subword rows individually; spelling is absent during inference.
        spellings = [semantic_spelling(s) for s in range(ROWS)]
        active = [s for s,piece in enumerate(spellings) if piece is not None]
        vocab = tok([spellings[s] for s in active], add_special_tokens=False)["input_ids"]
        ids = [group or [tok.eos_token_id or 0] for group in vocab]
        length = max(map(len, ids))
        pieces = torch.tensor([group + [0]*(length-len(group)) for group in ids], device=emb.device)
        valid = torch.arange(length, device=emb.device)[None, :] < torch.tensor(
            [len(group) for group in ids], device=emb.device)[:, None]
        for mat, target in zip((emb, out), anchors):
            values = (mat[pieces].float() * valid.unsqueeze(-1)).sum(1) / valid.sum(1,keepdim=True)
            target[active] = values.to(target.dtype)
    return anchors


class NativeRows(nn.Module):
    """Separate semantic anchors for input/output; one shared, trainable low-rank row delta."""
    def __init__(self, lm, tok, cfg, bundled=None):
        super().__init__()
        emb, out = lm.get_input_embeddings().weight, lm.get_output_embeddings().weight
        hidden = emb.shape[1]
        if bundled is None:
            anchors = initial_anchors(emb, out, tok, cfg)
        else:
            validate_anchors(bundled, {"settings":{"arm":cfg.arm}, "hidden_size":hidden})
            anchors = [bundled[k].to(emb) for k in ANCHOR_NAMES]
        self.register_buffer("inputs", anchors[0])
        self.register_buffer("outputs", anchors[1])
        self.coefficients = nn.Parameter(torch.zeros(ROWS, cfg.row_rank, device=emb.device))
        self.basis = nn.Parameter(torch.empty(cfg.row_rank, hidden, device=emb.device))
        nn.init.normal_(self.basis, std=0.02)
        self.bias = nn.Parameter(torch.zeros(ROWS, device=emb.device))

    def weights(self):
        delta = (self.coefficients @ self.basis).to(self.inputs.dtype)
        return self.inputs + delta, self.outputs + delta


def _device():
    # Keep CPU a portable test fallback. Production uses CUDA and BF16.
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _pad(seqs, pad, device, left=False):
    width = max(map(len, seqs))
    def fill(seq, value):
        extra = [value]*(width-len(seq))
        return extra + list(seq) if left else list(seq) + extra
    ids = torch.tensor([fill(s, pad) for s in seqs], dtype=torch.long, device=device)
    mask = torch.tensor([fill([1]*len(s), 0) for s in seqs], dtype=torch.long, device=device)
    return ids, mask


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class Engine(nn.Module):
    def __init__(self, backbone, cfg, device=None, *, anchors=None, dtype=None):
        super().__init__()
        if cfg.arm not in ("native","assembly") or cfg.init not in ("semantic","random"):
            raise ValueError("invalid arm or initialization")
        self.cfg = cfg
        self.device = torch.device(device) if device is not None else _device()
        torch.manual_seed(cfg.seed)
        dtype = dtype or (torch.bfloat16 if self.device.type == "cuda" else torch.float32)
        self._tokenizer_path = backbone
        self._tokenizer = None
        if anchors is not None and cfg.arm != "native":
            raise ValueError("only a native adapter can carry numerical anchors")
        self.lm = AutoModelForCausalLM.from_pretrained(backbone, torch_dtype=dtype,
                                                      local_files_only=True).to(self.device)
        if self.lm.config.model_type not in ("llama","qwen2"):
            raise ValueError("this pilot supports Llama and Qwen2 decoder architectures")
        self.lm.requires_grad_(False)
        self.vocab = self.lm.get_input_embeddings().num_embeddings
        self.family = self.lm.config.model_type
        self.cache_name = "cache" if "cache" in inspect.signature(self.lm.model.forward).parameters else "past_key_values"
        for layer in self.lm.model.layers:
            for name in ("q_proj","k_proj","v_proj","o_proj"):
                base = getattr(layer.self_attn, name)
                setattr(layer.self_attn, name, LowRankLinear(base, cfg.rank, cfg.alpha))
        tok = self.tokenizer if anchors is None else None
        self.native = NativeRows(self.lm, tok, cfg, anchors) if cfg.arm == "native" else None
        self._inference_rows = None
        eos = self.lm.generation_config.eos_token_id
        self.language_stops = set(eos if isinstance(eos,list) else [eos])
        self.language_stops.add(tok.eos_token_id if tok is not None else None)
        self.language_stops.discard(None)
        self.language_eos = tok.eos_token_id if tok is not None else None
        if self.language_eos is None:
            self.language_eos = min(self.language_stops)
        self.pad = (self.vocab+PAD) if self.native else self.language_eos

    @property
    def tokenizer(self):
        if self._tokenizer is None:
            self._tokenizer = AutoTokenizer.from_pretrained(self._tokenizer_path, local_files_only=True)
        return self._tokenizer

    def spec(self):
        return dict(settings=asdict(self.cfg), model_type=self.family, base_vocab=self.vocab,
                    hidden_size=self.lm.config.hidden_size, layers=len(self.lm.model.layers),
                    numerical_controls={"BEGIN":self.vocab+BEGIN,"PAD":self.vocab+PAD,"EOS":self.vocab+EOS})

    def trainable(self):
        return {name:p for name,p in self.named_parameters() if p.requires_grad}

    def prompt_ids(self, prompt):
        ids = self.tokenizer.encode(format_prompt(prompt,self.cfg.arm), add_special_tokens=True)
        return ids + ([self.vocab + BEGIN] if self.native else [])

    def training_example(self, row):
        prefix = self.prompt_ids(row["prompt"])
        if self.native:
            target = row["native"]
            if not target or target[-1] != wire.COMMIT or any(type(i) is not int or not 0 <= i < wire.VOCAB_SIZE for i in target):
                raise ValueError("invalid training target for " + row["id"])
            labels = list(target) + [EOS]
            response = [self.vocab + s for s in labels]
        else:
            labels = self.tokenizer.encode(row["assembly"], add_special_tokens=False)
            if not labels:
                raise ValueError("assembly target has no tokens for " + row["id"])
            labels = labels + [self.language_eos]
            response = labels
        # The last target is a label, never an input. Position j predicts j+1.
        return prefix + response[:-1], [-100]*(len(prefix)-1) + labels

    def _embed(self, ids, input_rows):
        emb = self.lm.get_input_embeddings()
        if self.native is None:
            return emb(ids)
        text = emb(ids.clamp(max=self.vocab-1))
        numeric = F.embedding((ids-self.vocab).clamp(min=0), input_rows)
        return torch.where((ids >= self.vocab).unsqueeze(-1), numeric, text)

    def loss(self, examples):
        ids, mask = _pad([p[0] for p in examples], self.pad, self.device)
        labels, _ = _pad([p[1] for p in examples], -100, self.device)
        rows = self.native.weights() if self.native else (None,None)
        hidden = self.lm.model(inputs_embeds=self._embed(ids,rows[0]), attention_mask=mask,
                               use_cache=False).last_hidden_state
        valid = labels != -100
        h, y = hidden[valid], labels[valid]
        if self.native:
            logits = F.linear(h, rows[1], self.native.bias.to(h.dtype))
            return F.cross_entropy(logits.float(), y), len(y)
        # Project only supervised positions. Checkpoint each chunk to bound memory
        # while backpropagating through the large frozen language output matrix.
        def chunk_loss(hs, targets):
            return F.cross_entropy(self.lm.get_output_embeddings()(hs).float(), targets, reduction="sum")
        losses = [checkpoint(chunk_loss, hs, ys, use_reentrant=False)
                  for hs,ys in zip(h.split(128),y.split(128))]
        return torch.stack(losses).sum() / len(y), len(y)

    def prepare_inference(self):
        self.eval()
        for layer in self.lm.model.layers:
            for name in ("q_proj","k_proj","v_proj","o_proj"):
                module = getattr(layer.self_attn, name)
                if isinstance(module,LowRankLinear):
                    setattr(layer.self_attn,name,module.merged())
        if self.native:
            with torch.no_grad():
                self._inference_rows = self.native.weights()
        return self

    @torch.inference_mode()
    def generate(self, prompts, max_tokens, constrained=True, temperature=0.0, top_k=0, seed=42):
        if not prompts:
            return []
        if temperature < 0 or top_k < 0:
            raise ValueError("temperature and top_k must be nonnegative")
        generator = torch.Generator(device=self.device).manual_seed(seed) if temperature > 0 else None
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        if self.training:
            raise RuntimeError("load an inference engine before generation")
        if self.native and constrained:
            from grammar import Grammar
            grammars = [Grammar() for _ in prompts]
        else:
            grammars = None
        rows = self._inference_rows or (None,None)
        encoded = [self.prompt_ids(prompt) for prompt in prompts]
        ids, mask = _pad(encoded, self.pad, self.device, left=True)
        seq = [[] for _ in prompts]
        stop, passes, times = [None]*len(seq), [0]*len(seq), [0.0]*len(seq)
        cache = None
        _sync(self.device)
        start = time.perf_counter()
        first_s = None
        for step in range(1, max_tokens+1):
            pos = (mask.cumsum(-1)-1).clamp_min(0)[:, -ids.shape[1]:]
            kwargs = {self.cache_name: cache} if cache is not None else {}
            output = self.lm.model(inputs_embeds=self._embed(ids,rows[0]), attention_mask=mask,
                                   position_ids=pos, use_cache=True, **kwargs)
            cache = getattr(output, self.cache_name)
            h = output.last_hidden_state[:, -1]
            logits = (F.linear(h, rows[1], self.native.bias.to(h.dtype)) if self.native
                      else self.lm.get_output_embeddings()(h))
            if self.native:
                logits[:, [BEGIN,PAD]] = -torch.inf
            if grammars:
                # A generic type/grammar mask sees only each generated prefix.
                valid = torch.zeros(logits.shape, dtype=torch.bool, device="cpu")
                for i, g in enumerate(grammars):
                    valid[i,PAD] = stop[i] is not None
                    if stop[i] is None:
                        choices = g.allowed()
                        if choices:
                            valid[i,choices] = True
                        else:
                            valid[i,PAD] = True
                            passes[i] = step
                            stop[i], times[i] = "grammar_dead_end", time.perf_counter()-start
                # Give finished rows one finite dummy logit for batched sampling.
                logits[:,PAD] = 0
                logits.masked_fill_(~valid.to(logits.device), -torch.inf)
            if temperature == 0:
                chosen = logits.argmax(-1).tolist()
            else:
                scores = logits.float() / temperature
                if 0 < top_k < scores.shape[-1]:
                    cutoff = scores.topk(top_k, dim=-1).values[:, -1:]
                    scores.masked_fill_(scores < cutoff, -torch.inf)
                chosen = torch.multinomial(scores.softmax(-1), 1, generator=generator).flatten().tolist()
            elapsed = time.perf_counter() - start
            if first_s is None:
                first_s = elapsed
            next_ids, keep = [], []
            for i, token in enumerate(chosen):
                if stop[i] is None:
                    passes[i] = step
                    if self.native and token == EOS:
                        stop[i] = "eos"
                    elif not self.native and token in self.language_stops:
                        stop[i] = "eos"
                    else:
                        seq[i].append(token)
                        if grammars:
                            grammars[i].push(token)
                        if self.native and token == wire.COMMIT:
                            stop[i] = "commit"
                    if stop[i] is None and step == max_tokens:
                        stop[i] = "length"
                    if stop[i] is not None:
                        times[i] = elapsed
                active = stop[i] is None
                next_ids.append(token + (self.vocab if self.native else 0) if active else self.pad)
                keep.append(int(active))
            if all(stop):
                break
            ids = torch.tensor(next_ids, device=self.device).unsqueeze(1)
            mask = torch.cat((mask, torch.tensor(keep, device=self.device).unsqueeze(1)), dim=1)
        batch_s = time.perf_counter() - start
        result = []
        for i, words in enumerate(seq):
            row = dict(ids=words, passes=passes[i], generation_s=times[i], stop_reason=stop[i],
                       first_token_s=first_s, batch_generation_s=batch_s,
                       batch_passes=step, prompt_tokens=len(encoded[i]))
            if not self.native:
                raw = self.tokenizer.decode(words, skip_special_tokens=True)
                row["raw"] = raw
                source = raw.strip()
                if source.startswith("<think>") and "</think>" in source:
                    source = source.split("</think>",1)[1].lstrip()
                if source.startswith(chr(96)*3):
                    source = source.partition("\n")[2]
                row["source"] = source.split(chr(96)*3,1)[0].strip()+"\n"
            result.append(row)
        return result


def _file(adapter):
    path = Path(adapter)
    return path / "adapter.pt" if path.is_dir() else path


def load_adapter(engine, saved):
    if saved["spec"] != engine.spec():
        raise ValueError("adapter configuration does not match model")
    params = engine.trainable()
    if set(params) != set(saved["parameters"]):
        raise ValueError("adapter parameter names differ")
    with torch.no_grad():
        for name,value in saved["parameters"].items():
            if params[name].shape != value.shape:
                raise ValueError("adapter shape mismatch for " + name)
            params[name].copy_(value)


def read_inference_adapter(source):
    path = _file(source)
    if path.suffix != ".safetensors":
        return torch.load(path, map_location="cpu", weights_only=True)
    from safetensors import safe_open
    with safe_open(str(path), framework="pt", device="cpu") as data:
        meta = data.metadata() or {}
        if meta.get("format") != "reflex-native-modality-v1":
            raise ValueError("unrecognized inference adapter format")
        spec = json.loads(meta["spec"])
        anchor_keys = [k for k in data.keys() if k.startswith("anchor.")]
        saved = {"spec":spec,"parameters":{k:data.get_tensor(k) for k in data.keys() if k not in anchor_keys}}
        if anchor_keys or "anchors" in meta:
            if meta.get("anchors") != "bf16-v1":
                raise ValueError("unknown numerical anchor format")
            saved["anchors"] = {k:data.get_tensor(k) for k in anchor_keys}
            validate_anchors(saved["anchors"],spec)
        return saved


def load_for_inference(backbone, adapter_or_none, arm, device=None, *, dtype=None):
    saved = None
    if adapter_or_none is not None:
        saved = read_inference_adapter(adapter_or_none)
    cfg = Settings(**saved["spec"]["settings"]) if saved is not None else Settings(arm)
    if cfg.arm != arm:
        raise ValueError("arm and adapter differ")
    engine = Engine(backbone,cfg,device=device,anchors=saved.get("anchors") if saved else None,dtype=dtype)
    if saved is not None:
        load_adapter(engine, saved)
    return engine.prepare_inference()
