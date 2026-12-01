"""Use the v0 transactional kernel with an in-process encoder in its own module."""

import importlib.util
import sys
from contextvars import ContextVar

from native_path import V0, link_stream, load_bridge, metrics_link_stream

# Give this adapter its own copy of the v0 module namespace. Existing v0
# kernels in the same process continue using the encoder they started with.
_name = "_reflex_native_v1_kernel"
_spec = importlib.util.spec_from_file_location(_name, V0 / "kernel.py")
_v0 = importlib.util.module_from_spec(_spec)
sys.modules[_name] = _v0
_spec.loader.exec_module(_v0)
_on_link = ContextVar("reflex_v1_install_observation", default=None)


def _encode(stream):
    try:
        observer = _on_link.get()
        if observer is not None:
            code, timings = metrics_link_stream(stream)
            observer(stream, code, timings)
            return code
        return link_stream(stream)
    except ValueError as exc:
        raise _v0.Rejected(_v0.Status.INVALID) from exc


_v0._encode = _encode


def kernel(path, *, preload=True):
    """Create/open an ordinary v0 SQLite store. Its frame worker remains isolated."""
    if preload:
        load_bridge()
    return _v0.Kernel(path)


def install(service, words, *, arena=65536, initial=b"", grant=(0, 0), on_link=None):
    from native_path import wire
    packet = _v0.creation(wire.from_symbols(words), arena=arena, initial=initial, grant=grant)
    token = _on_link.set(on_link)
    try:
        return _v0.Reply.unpack(service.dispatch(packet))
    finally:
        _on_link.reset(token)
