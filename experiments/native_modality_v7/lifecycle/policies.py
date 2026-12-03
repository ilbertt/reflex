"""Conventional comparators and independent intended-semantics oracle used only by the benchmark."""
from experiments.native_modality_v6.schedule_abi import PolicyDevice
from .device import NO_ACTION

EVENTS = (1, 2, 3, 4, 6)
PROFILES = ((1, 20, 80), (2, 10, 40))

def manual(fields, revision):
    kind, _, _, _, _, _, age, _, event, interactive, _ = fields
    preferred, batch, limit = PROFILES[revision - 1]
    if event not in EVENTS:
        return NO_ACTION
    immediate = kind == preferred
    allowed = immediate or age >= limit or (interactive == 0 and age >= batch)
    age_at_wake = -1 if allowed else batch if interactive == 0 else limit
    return allowed, int(immediate), False, age_at_wake

class Conventional:
    def __init__(self, mode):
        self.mode = mode
        self.revision = 1

    def decide(self, fields):
        if self.mode == "fixed-priority":
            return True, fields[1], False, -1
        if self.mode == "event-fifo":
            return True, 0, False, -1
        return manual(fields, self.revision)

class Legacy:
    def __init__(self, record):
        self.device = PolicyDevice(record['catalog'])
        replies = [self.device.step(p) for p in record['packets']]
        if not all(r[0] == 0 for r in replies) or self.device.program.revision != 1:
            raise ValueError("invalid recorded v6 stream")

    def decide(self, fields):
        return *self.device.decide(fields[:9]), -1
