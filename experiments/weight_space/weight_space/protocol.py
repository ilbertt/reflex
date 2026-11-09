"""Reference traces and interpretable neural programming rules.

Rules are used both to audit the benchmark and to construct neural weights.
They are not called by neural inference: evaluation only sees network logits.
"""
from __future__ import annotations

from dataclasses import dataclass

from .actions import ACTION_INDEX
from .sandbox import Scenario


@dataclass(frozen=True)
class Rule:
    action: str
    pc: int
    op: str
    status: str | None = None

    def hidden_weights(self) -> dict[str, int | str]:
        d: dict[str, int | str] = {"pc": self.pc, "op": self.op}
        if self.status is not None:
            d["status"] = self.status
        return d


def programming_rules() -> list[Rule]:
    """One conjunction detector per required (PC, operation, status) context."""
    rules: list[Rule] = []
    for op in ("read", "write"):
        for pc, action in enumerate(("copy_a0_fd", "copy_a1_buf", "copy_a2_len",
                                     f"set_a7_{op}", "ecall")):
            rules.append(Rule(action, pc, op))
        for status in ("success", "error"):
            rules += [Rule("set_a7_exit", 5, op, status),
                      Rule("exit_success" if status == "success" else "exit_failure", 6, op, status),
                      Rule("ecall", 7, op, status)]
        rules += [Rule("copy_a0_fd", 5, op, "eintr"),
                  Rule(f"set_a7_{op}", 6, op, "eintr"),
                  Rule("ecall", 7, op, "eintr")]
        # State after an EINTR retry returns at PC slot 8.
        for status in ("success", "error"):
            rules += [Rule("set_a7_exit", 8, op, status),
                      Rule("exit_success" if status == "success" else "exit_failure", 9, op, status),
                      Rule("ecall", 10, op, status)]
        if op == "write":
            rules += [Rule("advance_buf", 5, op, "partial"),
                      Rule("reduce_len", 6, op, "partial"),
                      Rule("copy_a0_fd", 7, op, "partial"),
                      Rule("copy_a1_buf", 8, op, "partial"),
                      Rule("copy_a2_len", 9, op, "partial"),
                      Rule("ecall", 10, op, "partial")]
            for status in ("success", "error"):
                rules += [Rule("set_a7_exit", 11, op, status),
                          Rule("exit_success" if status == "success" else "exit_failure", 12, op, status),
                          Rule("ecall", 13, op, status)]
    rules += [Rule("copy_a0_fd", 0, "close"), Rule("set_a7_close", 1, "close"),
              Rule("ecall", 2, "close")]
    for status in ("success", "eintr", "error"):
        rules += [Rule("set_a7_exit", 3, "close", status),
                  Rule("exit_success" if status == "success" else "exit_failure", 4, "close", status),
                  Rule("ecall", 5, "close", status)]
    rules += [Rule("copy_a0_exit_code", 0, "exit"), Rule("set_a7_exit", 1, "exit"),
              Rule("ecall", 2, "exit")]
    # No two rules for one context may disagree.
    contexts = {}
    for r in rules:
        key = (r.pc, r.op, r.status)
        assert key not in contexts, key
        contexts[key] = r.action
    assert len(rules) <= 96
    return rules


def reference_actions(s: Scenario) -> list[str]:
    """A static protocol program specialized only to the injected outcome script."""
    if s.op == "exit":
        return ["copy_a0_exit_code", "set_a7_exit", "ecall"]
    if s.op == "close":
        terminal = s.outcomes[0]
        return ["copy_a0_fd", "set_a7_close", "ecall", "set_a7_exit",
                "exit_success" if terminal == "success" and s.fd != 99 else "exit_failure", "ecall"]
    out = ["copy_a0_fd", "copy_a1_buf", "copy_a2_len", f"set_a7_{s.op}", "ecall"]
    first = "error" if s.fd == 99 else s.outcomes[0]
    if first == "eintr":
        out += ["copy_a0_fd", f"set_a7_{s.op}", "ecall"]
        final = s.outcomes[1]
    elif first == "partial" and s.op == "write":
        out += ["advance_buf", "reduce_len", "copy_a0_fd", "copy_a1_buf", "copy_a2_len", "ecall"]
        final = s.outcomes[1]
    else:
        final = first
    out += ["set_a7_exit", "exit_failure" if final in ("error", "eintr") else "exit_success", "ecall"]
    return out


def action_labels(s: Scenario) -> list[int]:
    return [ACTION_INDEX[a] for a in reference_actions(s)]
