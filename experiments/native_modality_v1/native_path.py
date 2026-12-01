"""Numerical RABI symbols → little-endian wire bytes → native x86-64 frame image."""

import ctypes
import sys
from pathlib import Path
from time import perf_counter_ns

HERE = Path(__file__).resolve().parent
V0 = HERE.parent / "native_computational_abi"
sys.path.insert(0, str(V0))
import wire

_entry = None


class Observation(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint64) for name in
                ("code_bytes", "instructions", "blocks", "decode_ns", "encode_ns", "link_ns")]


def load_bridge(path=None):
    """Load once during trusted setup. Importing the grammar does not load a linker."""
    global _entry
    if _entry is None:
        ext = "dylib" if sys.platform == "darwin" else "so"
        library = ctypes.CDLL(str(path or HERE / "bridge/target/release" / f"libreflex_native_path.{ext}"))
        fn = library.reflex_link_v0
        fn.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
                       ctypes.POINTER(Observation)]
        fn.restype = ctypes.c_uint32
        _entry = fn
    return _entry


def _compile(stream):
    out = (ctypes.c_ubyte * 65536)()
    obs = Observation()
    status = load_bridge()(stream, len(stream), out, len(out), ctypes.byref(obs))
    if status == 1:
        raise ValueError("invalid RABI stream")
    if status:
        raise RuntimeError(f"native linker status {status}")
    return ctypes.string_at(out, obs.code_bytes), obs


def metrics_link(words):
    """Link local (unshifted) RABI IDs. All elapsed times use monotonic nanoseconds."""
    start = perf_counter_ns()
    stream = wire.from_symbols(words)
    packed = perf_counter_ns()
    code, obs = _compile(stream)
    end = perf_counter_ns()
    metrics = {name: getattr(obs, name) for name, _ in Observation._fields_}
    metrics.update(symbols=len(words), wire_bytes=len(stream), pack_ns=packed-start,
                   dispatch_ns=end-start)
    return code, metrics


def link(words):
    return metrics_link(words)[0]


def link_stream(stream):
    """For a persistent kernel CREATE or PATCH carrying an already versioned stream."""
    return _compile(stream)[0]


def metrics_link_stream(stream):
    """Observe the actual linker invocation made inside a kernel transaction."""
    start = perf_counter_ns()
    code, obs = _compile(stream)
    stats = {name: getattr(obs, name) for name, _ in Observation._fields_}
    stats.update(wire_bytes=len(stream), symbols=(len(stream)-len(wire.MAGIC))//2,
                 dispatch_ns=perf_counter_ns()-start)
    return code, stats
