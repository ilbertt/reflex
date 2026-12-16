"""Persistent, text-free constrained choice provider for Qwen2.5-Coder-Instruct."""
import threading
import time

import torch
from transformers import DynamicCache


class Provider:
    """Own one externally loaded causal LM and at most one 4096-token KV cache.

    The model should already be on CUDA, in eval/bf16 mode, and configured for
    SDPA. Encoder-decoder models, legacy tuple caches, tensor parallelism,
    sampling, and generation APIs are intentionally unsupported.
    """

    def __init__(self, base, tok):
        self.base = base
        self.tok = tok
        self.use_cache = True  # Set False for stateless, full-prompt forwards.
        self.max_tokens = 4096
        self._lock = threading.RLock()
        self._cache = None
        self._cache_ids = ()
        self._scores = None
        self.base.eval()
        try:
            self.device = next(base.parameters()).device
        except StopIteration:
            self.device = base.device
        self._all_letter_ids = self._find_letter_ids()

    def _find_letter_ids(self):
        result = []
        for i in range(26):
            letter = chr(ord("A") + i)
            pieces = self.tok.encode(letter, add_special_tokens=False)
            if len(pieces) != 1:
                raise ValueError(f"{letter!r} is not one tokenizer token")
            token_id = int(pieces[0])
            if token_id == getattr(self.tok, "unk_token_id", None):
                raise ValueError(f"{letter!r} maps to the unknown token")
            result.append(token_id)
        if len(set(result)) != 26:
            raise ValueError("uppercase letter token IDs are not distinct")
        return tuple(result)

    @staticmethod
    def _check_cancel(cancelled):
        if cancelled.is_set():
            raise InterruptedError("choice cancelled")

    def _drop_cache(self):
        self._cache = None
        self._cache_ids = ()
        self._scores = None

    def _prompt(self, messages, choices):
        if not isinstance(messages, list) or not messages:
            raise ValueError("messages must be a nonempty list")
        if messages[-1].get("role") != "user":
            raise ValueError("ChatML messages must end with a user message")
        if not 1 <= len(choices) <= 26:
            raise ValueError("choices must contain 1..26 labels")
        if not all(isinstance(label, str) for label in choices):
            raise TypeError("choice labels must be strings")
        chat = [dict(message) for message in messages]
        content = chat[-1].get("content")
        if not isinstance(content, str):
            raise TypeError("the final user content must be a string")
        legend = "\n".join(
            f"{chr(ord('A') + i)}. {label}" for i, label in enumerate(choices)
        )
        letters = ", ".join(chr(ord("A") + i) for i in range(len(choices)))
        chat[-1]["content"] = (
            content
            + "\n\nCandidate legend:\n"
            + legend
            + f"\nReply with exactly one uppercase letter ({letters}) and nothing else."
        )
        ids = self.tok.apply_chat_template(
            chat, tokenize=True, add_generation_prompt=True
        )
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        ids = tuple(int(token_id) for token_id in ids)
        if not ids:
            raise ValueError("chat template produced an empty prompt")
        if len(ids) > self.max_tokens:
            raise ValueError(f"prompt exceeds {self.max_tokens} tokens")
        return ids, self._all_letter_ids[:len(choices)]

    def _answer(self, prompt_len, letter_ids, scores, reused, started):
        index = max(range(len(scores)), key=scores.__getitem__)
        return {
            "index": int(index),
            "scores": [float(score) for score in scores],
            "ids": [int(token_id) for token_id in letter_ids],
            "ms": (time.perf_counter() - started) * 1000.0,
            "prefill": int(prompt_len - reused),  # Newly evaluated tokens.
            "reused": int(reused),
        }

    def choose(self, messages: list[dict], choices: list[str],
               cancelled: threading.Event) -> dict:
        started = time.perf_counter()
        with self._lock:
            try:
                self._check_cancel(cancelled)
                prompt, letter_ids = self._prompt(messages, choices)
                prompt_len = len(prompt)
                reused = 0

                if not self.use_cache:
                    self._drop_cache()
                    past = None
                else:
                    if self._cache is not None:
                        old = self._cache_ids
                        limit = min(len(old), prompt_len)
                        while reused < limit and old[reused] == prompt[reused]:
                            reused += 1
                        if reused == prompt_len and len(old) == prompt_len:
                            if self._scores is not None:
                                return self._answer(
                                    prompt_len, letter_ids, self._scores,
                                    reused, started,
                                )
                        # A strict cached prefix lacks logits for its new last token.
                        if reused == prompt_len:
                            self._drop_cache()
                            reused = 0
                        elif reused:
                            self._cache.crop(reused)
                        else:
                            self._drop_cache()
                    past = self._cache if reused else DynamicCache()

                self._check_cancel(cancelled)
                suffix = prompt[reused:]
                input_ids = torch.tensor(
                    suffix, dtype=torch.long, device=self.device
                ).unsqueeze(0)
                cache_position = torch.arange(
                    reused, prompt_len, dtype=torch.long, device=self.device
                )
                with torch.inference_mode():
                    output = self.base(
                        input_ids=input_ids,
                        logits_to_keep=1,
                        past_key_values=past,
                        cache_position=cache_position,
                        use_cache=self.use_cache,
                        return_dict=True,
                    )
                self._check_cancel(cancelled)

                final_logits = output.logits[0, -1].detach().float()
                letter_tensor = torch.tensor(
                    letter_ids, dtype=torch.long, device=final_logits.device
                )
                selected_logits = final_logits.index_select(0, letter_tensor)
                scores = selected_logits.cpu().tolist()

                if self.use_cache:
                    new_cache = output.past_key_values
                    if not isinstance(new_cache, DynamicCache):
                        raise TypeError("Transformers DynamicCache output is required")
                    if new_cache.get_seq_length() != prompt_len:
                        raise RuntimeError("model returned an inconsistent KV cache length")
                    self._cache = new_cache
                    self._cache_ids = prompt
                    self._scores = scores
                return self._answer(
                    prompt_len, letter_ids, scores, reused, started
                )
            except BaseException:
                # A failed forward may have appended partial K/V in place.
                self._drop_cache()
                raise

    def numerics_test(self, messages, choices, cancelled=None,
                      atol=0.05, rtol=0.01):
        """Compare uncached, fresh-cache, and cropped-cache-prefix execution.

        This destructive diagnostic leaves no cache behind. Raw final-position
        logits are compared; choices and candidate token IDs must also match.
        """
        cancelled = cancelled or threading.Event()
        with self._lock:
            previous = self.use_cache
            try:
                self.use_cache = False
                plain = self.choose(messages, choices, cancelled)
                self.use_cache = True
                fresh = self.choose(messages, choices, cancelled)
                runs = [fresh]
                if len(self._cache_ids) > 1:
                    keep = len(self._cache_ids) - 1
                    self._cache.crop(keep)
                    self._cache_ids = self._cache_ids[:keep]
                    self._scores = None
                    runs.append(self.choose(messages, choices, cancelled))
                reference = torch.tensor(plain["scores"], dtype=torch.float32)
                close = True
                max_abs = 0.0
                for run in runs:
                    values = torch.tensor(run["scores"], dtype=torch.float32)
                    close = close and bool(torch.allclose(
                        reference, values, atol=atol, rtol=rtol
                    ))
                    max_abs = max(max_abs, float((reference - values).abs().max()))
                ok = close and all(
                    run["index"] == plain["index"] and run["ids"] == plain["ids"]
                    for run in runs
                )
                return {
                    "ok": bool(ok),
                    "index": plain["index"],
                    "cached_indices": [run["index"] for run in runs],
                    "max_abs": max_abs,
                    "reused": [run["reused"] for run in runs],
                }
            finally:
                self.use_cache = previous
                self._drop_cache()
