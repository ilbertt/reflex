"""Numerical directory; projection is independent of request language."""
from dataclasses import asdict, dataclass
from typing import Final

from ..native_modality_v25.wire import delta, describe
from .wire import View, Worker

Directory = dict[int, View]
CHANNELS: Final = ("records", "cells", "objectives", "workers", "functions", "events", "resources")


@dataclass(frozen=True, slots=True)
class Scope:
    visible: frozenset[str] = frozenset(CHANNELS)
    handles: frozenset[int] | None = None

    def contains(self, family: str, handle: int) -> bool:
        return family in self.visible and (self.handles is None or handle in self.handles)


def directory(view: View, workers: tuple[Worker, Worker], scope: Scope = Scope()) -> Directory:
    result = {}
    for handle, obj in describe(view).items():
        family = "functions" if obj["type"] == "function" else "records"
        if scope.contains(family, handle):
            result[handle] = obj
    for family in ("objectives", "cells"):
        for item in view[family]:
            if scope.contains(family, item["id"]):
                result[item["id"]] = dict(item, type=family[:-1], revision=view["revision"])
    for worker in workers:
        if scope.contains("workers", worker.handle):
            result[worker.handle] = dict(asdict(worker), type="worker", id=worker.handle)
    return result


def changes(previous: Directory, current: Directory) -> dict[int, View | None]:
    return delta(previous, current)
