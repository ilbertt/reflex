"""Public numerical wire contract for the v5 simulated event device."""
from enum import IntEnum


class A(IntEnum):
    DISCOVER, BEGIN, ADD, SAVE, REGISTER, UNREGISTER, PROBE, STATUS, ABORT = range(1, 10)
    TX_BEGIN, TX_COMMIT, TX_ABORT, INSPECT_JOB, INSPECT_FILE, HANDLERS = range(10, 16)


class Op(IntEnum):
    (CONST, EVENT_FIELD, RESOURCE, FILE_FIELD, JOB_FIELD, EQ, LT, LE, AND, NOT, CALL, CALL_IF,
     EACH_JOB, EACH_FILE, ENQUEUE, START_IF, DEFER_IF, CANCEL_IF, PRIORITY_IF, MOVE_IF, READ,
     SAMPLE, WRITE, PEER_MAX, TRUE, PEER_MIN) = range(1, 27)


class T(IntEnum):
    VOID, INT, BOOL, FILE, JOB, EVENT, BUFFER = range(7)


class E(IntEnum):
    ARRIVAL, MODIFY, TIMER, INPUT, COMPLETE, RESOURCE, DEVICE = range(1, 8)


VOID, INT, BOOL, FILE, JOB, EVENT, BUFFER = T
DISCOVER, BEGIN, ADD, SAVE, REGISTER, UNREGISTER, PROBE, STATUS, ABORT = list(A)[:9]
(CONST, EVENT_FIELD, RESOURCE, FILE_FIELD, JOB_FIELD, EQ, LT, LE, AND, NOT, CALL, CALL_IF,
 EACH_JOB, EACH_FILE, ENQUEUE, START_IF, DEFER_IF, CANCEL_IF, PRIORITY_IF, MOVE_IF, READ,
 SAMPLE, WRITE, PEER_MAX, TRUE, PEER_MIN) = Op

OK, BAD, TYPE, HANDLE, STALE, DENIED, QUOTA, CONFLICT = range(8)
# Capability bits apply transitively to instructions, dependencies and queued execution.
OBSERVE, DATA, QUEUE, EXECUTE, PUBLISH = 1, 2, 4, 8, 16
ALL_CAPS = 31
# Stable state-domain masks for typed executable catalogues.
CLOCK, RESOURCES, FILES, JOBS, OBJECTS = 1, 2, 4, 8, 16
# Dynamic preconditions, in addition to the static signature and dataflow checker.
NEEDS_FILE, NEEDS_JOB, NEEDS_CAPACITY, NEEDS_IMAGE, NEEDS_DIR = 1, 2, 4, 8, 16
