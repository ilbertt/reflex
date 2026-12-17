"""In-process native GS1 dynamic choices; imports stay lightweight for tests."""
import math
import threading
import time

MODELS = {
    "0.8B": ("bigai/GS1-0.8B", "cfd8b0eb8ba39b398d3d3750468792efbbfb01cd", "apache-2.0"),
    "2B": ("bigai/GS1-2B", "75a6585c091abd1ebf7d6f7785f8721cb773e158", "apache-2.0"),
    "4B": ("bigai/GS1-4B", "4b1d01425ec498181f94ce7d5bda637e7c22a3ee", "apache-2.0"),
}


class GS1Provider:
    def __init__(self, engine):
        self.engine = engine
        self._tenant = f"native-choice-{id(self):x}"
        self._lock = threading.Lock()
        self._closed = False

    @classmethod
    def load(cls, size="0.8B", **options):
        """Load an immutable HF snapshot through the native Engine.

        Native defaults are CUDA/BF16/reference; pass device, precision,
        cache_dir or local_files_only in options to override them.
        """
        repo, revision, _ = MODELS[size]
        from gs1.inference.engine import Engine
        return cls(Engine.from_pretrained(repo, revision=revision, **options))

    def close(self):
        with self._lock:
            if not self._closed:
                self._closed = True
                self.engine.close()

    @staticmethod
    def _messages(messages):
        if not isinstance(messages, list) or len(messages) > 64:
            raise ValueError("messages must be a list of at most 64 entries")
        roles = {"system", "user", "assistant"}
        if any(not isinstance(m, dict) or set(m) != {"role", "content"} or
               m["role"] not in roles or not isinstance(m["content"], str) for m in messages):
            raise ValueError("invalid chat message")
        return [{"role": m["role"], "content": m["content"]} for m in messages]

    @staticmethod
    def _question(question):
        if (not isinstance(question, dict) or set(question) != {"id", "instructions", "choices"}
                or not isinstance(question["id"], str) or not question["id"]
                or not isinstance(question["instructions"], str)):
            raise ValueError("invalid native question")
        choices = question["choices"]
        if (not isinstance(choices, list) or not 1 <= len(choices) <= 26
                or any(not isinstance(choice, str) for choice in choices)):
            raise ValueError("choices must contain 1..26 strings")
        return {
            "type": "choice",
            "instructions": question["instructions"],
            "criteria": {str(i): choice for i, choice in enumerate(choices)},
        }

    def choose(self, messages, choices, cancelled):
        """Return the v24 numerical result; IDs are zero-based choice positions."""
        question = {"id": "choice", "instructions": "Select the best option for the conversation.",
                    "choices": choices}
        return self.choose_questions(messages, [question], cancelled)["choice"]

    def choose_questions(self, messages, questions, cancelled):
        """Evaluate ordered question dictionaries over one shared native state.

        Each question has id, instructions and choices. The returned insertion-
        ordered dict maps IDs to v24-shaped results. prefill/reused are whole-
        request token totals repeated in each result, not per-question totals.
        """
        if cancelled.is_set():
            raise InterruptedError()
        state = self._messages(messages)
        if not isinstance(questions, (list, tuple)) or not 1 <= len(questions) <= 16:
            raise ValueError("questions must be a nonempty list or tuple")
        native = {}
        for question in questions:
            value = self._question(question)
            if question["id"] in native:
                raise ValueError("duplicate question ID")
            native[question["id"]] = value
        expected = {qid: tuple(question["criteria"]) for qid, question in native.items()}

        with self._lock:
            if self._closed:
                raise RuntimeError("provider is closed")
            if cancelled.is_set():
                raise InterruptedError()
            from gs1.model.schema import DecisionRequest
            model = getattr(self.engine, "identity", {}).get("resolved_model", "GS1")
            request = DecisionRequest.model_validate(
                {"model": model, "state": state, "questions": native})
            started = time.perf_counter()
            compiled = self.engine.compiler.compile(request)
            if compiled.candidate_order != expected:
                raise ValueError("native candidate order differs from request")
            if cancelled.is_set():
                raise InterruptedError()
            shared = self.engine.mode == "shared"
            if shared and self.engine.runtime_profile is None:
                raise RuntimeError("Shared scoring requires a qualified runtime profile")
            try:
                import torch
                with torch.inference_mode():
                    values = self.engine.predict(
                        compiled, tenant=self._tenant,
                        mode="shared" if shared else "reference", cancelled=cancelled.is_set)
            except TimeoutError as error:
                if not cancelled.is_set():
                    raise
                raise InterruptedError() from error
            if cancelled.is_set():
                raise InterruptedError()
            if not isinstance(values, dict) or values.keys() != native.keys():
                raise ValueError("native question identities differ from request")

            results = {}
            for qid, question in native.items():
                try:
                    scores = values[qid].log_p_final.tolist()
                except (AttributeError, TypeError) as error:
                    raise ValueError("missing native log probabilities") from error
                count = len(question["criteria"])
                if (not isinstance(scores, list) or len(scores) != count
                        or any(isinstance(x, bool) or not isinstance(x, (int, float))
                               or not math.isfinite(x) for x in scores)):
                    raise ValueError("malformed native log probabilities")
                scores = [float(x) for x in scores]
                if max(scores) > 0 or abs(sum(map(math.exp, scores))-1) > 1e-5:
                    raise ValueError("Unnormalized native distribution")
                results[qid] = {
                    "index": max(range(count), key=scores.__getitem__),
                    "prefill": compiled.input_tokens,
                    "reused": 0,
                    "ms": (time.perf_counter() - started) * 1000,
                    "ids": list(range(count)),
                    "scores": scores,
                }
            stats = self.engine.last_stats
            reused = (len(compiled.state) if shared and stats.get("cache_hit")
                      and not stats.get("runtime_profile_fallback") else 0)
            for result in results.values():
                result["reused"] = reused
            return results
