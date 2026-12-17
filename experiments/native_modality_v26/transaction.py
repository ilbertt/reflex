"""One speculative guest generation. A lost commit reply is not a failed save."""
from dataclasses import dataclass
from threading import Event

from ..native_modality_v25.scope import check_scope
from ..native_modality_v25.wire import Refused
from .wire import Machine, ProtocolError, View


class Superseded(RuntimeError):
    """Caller must reobserve, never rebase a write on the latest revision."""


class Uncertain(RuntimeError):
    """Guest may have acted. Do not send further commands on this channel."""


@dataclass(frozen=True, slots=True)
class Ticket:
    base: int
    identity: int

    def matches(self, view: View) -> bool:
        return (view["receipt"] == self.identity and view["committed"] == self.base + 1
                and view["revision"] == self.base + 1 and not view["tx"])


class Draft:
    """One writer advances a draft; no guest transaction until the first change."""

    def __init__(self, machine: Machine, ticket: Ticket, cancel: Event):
        self.machine = machine
        self.ticket = ticket
        self.cancel = cancel
        self.actions: list[list[int]] = []
        self.open = False

    def current(self) -> View:
        if self.cancel.is_set():
            raise InterruptedError
        state = self.machine.state()
        if state["revision"] != self.ticket.base or state["tx"] != (self.ticket.identity if self.open else 0):
            raise Superseded
        return state

    def stage(self, row: list[int]) -> View:
        with self.machine.lock:
            before = self.current()
            seq = len(self.actions)
            if not row or not 10 <= row[0] <= 39 or 30 <= row[0] <= 37 or seq >= 96:
                raise ProtocolError("Invalid draft action.")
            rev, tx = self.ticket.base, self.ticket.identity
            if not self.open:
                try:
                    self.machine.request([1, rev, tx])
                except Refused:
                    raise
                except (OSError, ProtocolError, ValueError) as error:
                    # The guest may own tx even though we have no aligned
                    # response stream on which to confirm or abort it.
                    raise Uncertain from error
                self.open = True
            after = self.machine.request([row[0]+256*seq, rev, tx, *row[1:]])
            if row[0] in (12, 14, 15, 19, 21, 22, 23):
                check_scope(before, after, [row])
            self.actions.append(row.copy())
            return after

    def abort(self) -> None:
        with self.machine.lock:
            if self.open:
                self.machine.request([3, self.ticket.base, self.ticket.identity])
                self.open = False

    def commit(self) -> View:
        with self.machine.lock:
            if not self.open or not self.actions:
                raise Superseded
            preview = self.current()
            self.open = False
            try:
                saved = self.machine.request([2, self.ticket.base, self.ticket.identity])
            except Refused:
                self.open = True
                raise
            except (OSError, ProtocolError, ValueError) as error:
                raise Uncertain from error
            if not self.ticket.matches(saved) or any(
                preview[key] != saved[key] for key in ("rows", "columns", "functions", "objectives", "cells", "title")
            ):
                raise Uncertain
            return saved
