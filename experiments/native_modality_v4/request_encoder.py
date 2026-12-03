"""Frozen pretrained request vectors for storage. No generated tokens or LM prediction head."""
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from . import corpus
from .controller import digest, evaluate, fit, save_json
from .controller_codec import REQUEST_WIDTH
from .controller_run import synchronize

MODEL = "Qwen/Qwen2.5-Coder-7B-Instruct"
REVISION = "c03e6d358207e414f1eca0bb1891e29f1db0e242"
PROJECTION_SEED = 20261203
DESIGN = (("interactive_memory", 42), ("interactive_memory", 91), ("interactive_memory", 137),
          ("direct", 42), ("assembly", 42))


def projection(hidden_width):
    rng = np.random.Generator(np.random.PCG64(PROJECTION_SEED))
    return rng.standard_normal((hidden_width, REQUEST_WIDTH), dtype=np.float32)


def project(hidden, matrix):
    # Pool the one real unpadded sequence. No assistant template or target tokens.
    pooled = hidden[0].float().mean(0)
    vector = torch.matmul(pooled, matrix)
    return torch.nn.functional.normalize(vector, dim=0).cpu().numpy()


def verified_sources(model_dir):
    checks = Path(__file__).parent / "infra" / "weights.sha256"
    files = {}
    for line in checks.read_text().splitlines():
        expected, name = line.split()
        actual = digest(model_dir / name)
        if actual != expected:
            raise ValueError(f"mismatched frozen weights: {name}")
        files[name] = actual
    for name in ("config.json", "tokenizer_config.json", "tokenizer.json", "vocab.json", "merges.txt"):
        files[name] = digest(model_dir / name)
    return files


class RequestEncoder:
    """One frozen model per process, with isolated fit/evaluation request caches."""
    def __init__(self, model_dir, device):
        from transformers import AutoModel, AutoTokenizer
        import transformers
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("the measured encoder protocol requires a RunPod GPU")
        model_dir = Path(model_dir)
        sources = verified_sources(model_dir)
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        self.network = AutoModel.from_pretrained(model_dir, local_files_only=True,
                                                 dtype=torch.bfloat16).to(self.device).eval()
        self.network.requires_grad_(False)
        if self.network.config.model_type != "qwen2" or self.network.config.hidden_size != 3584:
            raise ValueError("unexpected frozen encoder architecture")
        matrix = projection(self.network.config.hidden_size)
        self.matrix = torch.from_numpy(matrix).to(self.device)
        self.spec = dict(model=MODEL, revision=REVISION, files_sha256=sources, hidden_width=matrix.shape[0],
                         request_width=REQUEST_WIDTH, dtype="bfloat16", pooling="raw prompt final layer mean FP32",
                         projection="numpy PCG64 standard_normal float32, matrix multiply, unit L2",
                         projection_seed=PROJECTION_SEED, projection_sha256=hashlib.sha256(matrix.tobytes()).hexdigest())
        self.software = dict(transformers=transformers.__version__, torch=torch.__version__, numpy=np.__version__)
        self.network_calls = 0
        self._counter = self.network.register_forward_pre_hook(self._count)
        self.new_stage("uninitialized", ())
        self.reset_statistics()

    def _count(self, *_):
        self.network_calls += 1

    def new_stage(self, label, allowed):
        self.stage = label
        self.allowed = None if allowed is None else frozenset(allowed)
        self.cache = {}
        self.cold = False

    def reset_statistics(self):
        self.statistics = dict(requests=0, cache_hits=0, forward_calls=0, encoding_seconds=0.,
                               input_tokens_computed=0)
        self.last = {}

    @contextmanager
    def fresh_requests(self):
        if self.stage != "evaluation":
            raise ValueError("live requests require an evaluation session")
        self.cold = True
        try:
            yield
        finally:
            self.cold = False

    @torch.inference_mode()
    def features(self, prompt):
        if type(prompt) is not str or self.allowed is not None and prompt not in self.allowed:
            raise ValueError("encoder input outside its authorized split")
        start = time.perf_counter()
        hit = not self.cold and prompt in self.cache
        calls_before = self.network_calls
        if hit:
            value, tokens = self.cache[prompt]
        else:
            ids = self.tokenizer(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"].to(self.device)
            tokens = ids.shape[1]
            if not 0 < tokens <= 256:
                raise ValueError("storage request outside frozen token budget")
            hidden = self.network(input_ids=ids, use_cache=False, return_dict=True).last_hidden_state
            value = project(hidden, self.matrix)
            synchronize(self.device)
            if not self.cold:
                self.cache[prompt] = value, tokens
        calls = self.network_calls - calls_before
        if calls != int(not hit):
            raise RuntimeError("unexpected number of frozen encoder forward calls")
        elapsed = time.perf_counter() - start
        self.last = dict(mode="live_fresh" if self.cold else self.stage,
                         cache_hit=hit, forward_calls=calls, input_tokens=tokens, seconds=elapsed,
                         feature_sha256=hashlib.sha256(value.tobytes()).hexdigest())
        totals = self.statistics
        totals["requests"] += 1
        totals["cache_hits"] += int(hit)
        totals["forward_calls"] += calls
        totals["encoding_seconds"] += elapsed
        totals["input_tokens_computed"] += tokens * calls
        return value


def train_prompts():
    prompts = {c.prompt for c in corpus.cases("train")}
    prompts.update(prompt for _, prompt, _ in corpus.memory_lessons())
    return prompts


def run(args):
    torch.set_num_threads(1)
    encoder = RequestEncoder(args.model, args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = dict(encoder=encoder.spec, software=encoder.software, model_loads=1, runs={})
    if args.stage == "fit":
        encoder.new_stage("train", train_prompts())
        metadata["allowed_train_prompt_digests"] = sorted(hashlib.sha256(p.encode()).hexdigest()
                                                         for p in encoder.allowed)
    for arm, seed in DESIGN:
        root = args.output / f"{arm}-{seed}"
        config = argparse.Namespace(arm=arm, seed=seed, coverage="full", steps=600, batch=24,
                                    hidden=96, lr=.003, device=args.device, validation_only=False)
        encoder.reset_statistics()
        if args.stage == "fit":
            # Share only frozen features for allowed training prompts across fits.
            fit(config, root, encoder=encoder)
        else:
            # Even exact familiar prompts receive a fresh encoding in this eval.
            encoder.new_stage("evaluation", None)
            evaluate(config, root, encoder=encoder)
        stats = dict(encoder.statistics, unique_cached_prompts=len(encoder.cache))
        metadata["runs"][root.name] = stats
        save_json(root / (args.stage + "-encoder.json"), dict(spec=encoder.spec, **stats))
        save_json(args.output / (args.stage + "-encoder-manifest.json"), metadata)
        print(f"Completed {args.stage} {root.name}: {stats}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit","evaluate"))
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
