"""Loopback-only model services. No text replies on the numerical socket."""
import argparse
import hmac
import json
import secrets
import socketserver
import threading
import time
from contextlib import ExitStack

from ..native_modality_v24 import service as binary
from .gs1_provider import GS1Provider, MODELS


def load(name: str, offline: bool = True) -> tuple[object, dict]:
    import torch

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    if name == "14b":
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from ..native_modality_v24.provider import Provider
        repo, revision = binary.MODELS[name]
        options = dict(revision=revision, trust_remote_code=False, local_files_only=offline)
        tok = AutoTokenizer.from_pretrained(repo, **options)
        model = AutoModelForCausalLM.from_pretrained(
            repo, **options, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
            device_map={"": 0}, use_safetensors=True,
        ).eval().requires_grad_(False)
        provider = Provider(model, tok)
    else:
        repo, revision, _ = MODELS[name]
        from gs1.inference.engine import Engine
        from huggingface_hub import snapshot_download

        # Resolve only the data that pilot.sh stages, not Hub-side Python.
        directory = snapshot_download(repo_id=repo, revision=revision, local_files_only=offline,
                                      allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja", "*.model"])
        provider = GS1Provider(Engine.from_pretrained(directory, local_files_only=True))
    torch.cuda.synchronize()
    metrics = dict(model=repo, revision=revision, load_seconds=time.monotonic()-start,
                   peak_bytes=torch.cuda.max_memory_allocated(), gpu=torch.cuda.get_device_name(0))
    if name == "14b":
        metrics["prefix_check"] = provider.numerics_test(
            [{"role": "user", "content": "Select a data type for counting items."}],
            ["Integer", "Text", "Date"])
        provider.use_cache = bool(metrics["prefix_check"]["ok"])
    return provider, metrics


class Talk:
    """Deliberation can only emit inert display text; holds no machine references."""

    def __init__(self, provider):
        self.provider = provider

    def answer(self, mode: str, turns: list[str], cancelled: threading.Event) -> str:
        import torch
        from transformers import StoppingCriteriaList

        model = self.provider
        instructions = {
            "answer": "Answer the last question naturally. No claims of executing or saving anything.",
            "clarify": "Ask one concise question for the missing information. Do not assume values.",
            "objective": "Restate the user's goal and constraints only. No actions, steps, algorithms or solutions.",
        }
        system = ("You are Reflex. You can discuss topics, remember typed records and compute. "
                  "You do not have a workspace connection in this channel. For workspace facts "
                  "refer the user to the verified display. Never invent results. No code. "
                  + instructions[mode])
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": "\n".join(turns)}]
        deadline = time.monotonic()+35

        def stop(input_ids, scores, **kwargs):
            return torch.full((input_ids.shape[0],), cancelled.is_set() or time.monotonic() > deadline,
                              dtype=torch.bool, device=input_ids.device)

        with model._lock, torch.inference_mode():
            if cancelled.is_set():
                raise InterruptedError
            prompt = model.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            ids = model.tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
            length = ids.input_ids.shape[1]
            if length > 3072:
                raise ValueError("Too many tokens")
            output = model.base.generate(**ids, max_new_tokens=160, do_sample=False,
                                         stopping_criteria=StoppingCriteriaList([stop]))
            if cancelled.is_set() or time.monotonic() > deadline:
                raise InterruptedError
            return model.tok.decode(output[0, length:], skip_special_tokens=True).strip()


class TalkHandler(socketserver.BaseRequestHandler):
    def handle(self):
        sock = self.request
        sock.settimeout(45)
        pending = self.server.pending
        try:
            kind, key, auth = binary.receive(sock)
            if kind or key or not hmac.compare_digest(auth, self.server.secret):
                return
            binary.send(sock, 0, 0, b"")
            kind, key, payload = binary.receive(sock)
            if not key:
                return
            if kind == 2:
                with self.server.guard:
                    if key in pending:
                        pending[key].set()
                return
            if kind != 5:
                return
            mode, turns = json.loads(payload)
            if (mode not in ("answer", "clarify", "objective") or not isinstance(turns, list)
                    or not 1 <= len(turns) <= 5 or any(not isinstance(s, str) or len(s) > 1024 for s in turns)):
                return
            cancel = threading.Event()
            with self.server.guard:
                if key in pending or len(pending) >= 2:
                    return
                pending[key] = cancel
            try:
                text = self.server.talk.answer(mode, turns, cancel)
                if not cancel.is_set():
                    binary.send(sock, 6, key, text.encode())
            finally:
                with self.server.guard:
                    del pending[key]
        except (OSError, ValueError, TypeError, RecursionError):
            return


class TalkServer(socketserver.ThreadingTCPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, talk, port):
        self.secret = binary.token()
        self.talk = talk
        self.pending = {}
        self.guard = threading.Lock()
        super().__init__(("127.0.0.1", port), TalkHandler)


class Conversation(binary.Remote):
    def answer(self, mode: str, turns: list[str], cancelled: threading.Event) -> str:
        key = secrets.randbits(62)+1
        with self._open() as sock:
            with self.lock:
                if cancelled.is_set() or self.active is not None:
                    raise InterruptedError
                self.sock, self.active = sock, key
            try:
                binary.send(sock, 5, key, json.dumps([mode, turns]).encode())
                kind, reply, payload = binary.receive(sock)
                if kind != 6 or key != reply or cancelled.is_set():
                    raise InterruptedError
                return payload.decode()
            finally:
                with self.lock:
                    if self.active == key:
                        self.sock = self.active = None


class Scorer(binary.Remote):
    """Reconnect once on a dead idle socket. Never retry a guest action."""

    def choose(self, messages, choices, cancelled):
        try:
            return super().choose(messages, choices, cancelled)
        except ConnectionError:
            if cancelled.is_set():
                raise InterruptedError
            result = super().choose(messages, choices, cancelled)
            return dict(result, reconnected=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["14b", *MODELS], required=True)
    parser.add_argument("--port", type=int, default=8261)
    parser.add_argument("--seconds", type=int, default=900)
    args = parser.parse_args()
    if not 1 <= args.seconds <= 7200 or not 1024 <= args.port <= 65534:
        parser.error("Choose a nonprivileged port and a 1–7200 second lease.")
    binary.token()
    provider, telemetry = load(args.model)
    with ExitStack() as stack:
        if args.model != "14b":
            stack.callback(provider.close)
        score = stack.enter_context(binary.Server(provider, args.port))
        if args.model == "14b":
            talk = stack.enter_context(TalkServer(Talk(provider), args.port+1))
            threading.Thread(target=talk.serve_forever, daemon=True).start()
            stack.callback(talk.shutdown)
        timer = threading.Timer(args.seconds, score.shutdown)
        timer.daemon = True
        timer.start()
        stack.callback(timer.cancel)
        print(json.dumps({"ready": True, **telemetry}), flush=True)
        score.serve_forever()


if __name__ == "__main__":
    main()
