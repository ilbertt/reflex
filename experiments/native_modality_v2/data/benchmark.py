"""Functional scoring from independent Python state laws and bounded guest execution."""
from pathlib import Path
import random
import struct
import sys

V1 = Path(__file__).resolve().parents[2] / "native_modality_v1"
sys.path.insert(0, str(V1))
import corpus as legacy
from frame import PIXEL_BYTES, run_frame

MASK = 2**32 - 1


def expected(row, state, pixels, tick, keys):
    """Apply one specified frame in place. Uses neither target code nor target IDs."""
    spec = row["oracle"]
    family, method = spec["family"], spec.get("method")
    if not row["id"].startswith("v2."):
        return legacy.expected(spec, state, pixels, tick, keys)
    a, b = struct.unpack_from("<II", state)
    source = {"A": a, "B": b, "tick": tick, "keys": keys}
    old = legacy.get(state, 16)
    if family == "signal_meter":
        sample = source[spec["channel"]] * spec["scale"] & spec["mask"]
        reading = {
            "integrate": old + sample, "peak": max(old, sample), "floor": min(old, sample),
            "fall": old - (old > sample), "rise": old + (old < sample),
            "change": abs(old - sample), "decay": (old >> 1) + sample, "toggle": old ^ sample,
        }[method]
        legacy.put(state, 16, reading)
        legacy.put(pixels, 0, reading)
    elif family == "memory_router":
        index = source[spec["selector"]] % 4
        location = 32 + 4 * index
        old_cell, datum = legacy.get(state, location), source[spec["channel"]]
        value = {"add":old_cell + datum, "clear_bits":old_cell & ~datum, "product":old_cell * datum + 1,
                 "remember":datum, "max":max(old_cell, datum), "toggle":old_cell ^ datum}[method]
        legacy.put(state, location, value)
        legacy.put(pixels, 4, value)
    elif family == "sample_scope":
        samples = struct.unpack_from("<" + "I" * (spec["n"] + spec["gap"]), state, 32)
        for x in range(spec["n"]):
            u, v = samples[x], samples[x + spec["gap"]]
            value = {"difference":u - v, "mix":u ^ v, "choice":max(u, v), "intersection":u & v,
                     "weighted":2 * u + v, "product":u * v}[method] % 256
            legacy.put(pixels, x * 4, value * 0x010101)
    elif family == "ring_recorder":
        index = old % spec["n"]
        pos = 32 + index * 4
        legacy.put(pixels, 0, legacy.get(state, pos))
        legacy.put(state, pos, source[spec["channel"]])
        legacy.put(state, 16, (index + 1) % spec["n"])
    elif family == "key_history":
        bit = int(bool(keys & spec["mask"]))
        history = ((old * 2 + bit) if method == "left" else ((old & 255) // 2 + bit * 128)) % 256
        legacy.put(state, 16, history)
        legacy.put(pixels, 640, history)
    else:
        raise ValueError(f"unknown family {family}")


def tapes(hidden, seed):
    rng = random.Random((645329 if hidden else 84217) if seed is None else seed)
    for trial in range(2 if hidden else 1):
        state = bytearray(rng.randbytes(65536))
        legacy.put(state, 16, 27 if trial == 0 else MASK - 2)
        if trial == 0:
            for i, initial in enumerate((MASK,3,7,1)):
                legacy.put(state,32 + 4*i,initial)
        pixels = bytearray(rng.randbytes(PIXEL_BYTES))
        frames = []
        # Stagger the four channels around the initial reading. Identical low bytes
        # on the opening frame can make unrelated running minima indistinguishable forever.
        keys = [16,8,2,31,31,0,1,16,rng.randrange(32),rng.randrange(32)]
        a_low = [7,18,40,9,55,0,5,60,20,1]
        b_low = [34,11,57,3,22,10,63,0,41,12]
        t_low = [24,60,8,4,0,54,10,21,6,9]
        if hidden:
            keys[:5] = [8,2,31,31,16]
            a_low[:4], b_low[:4], t_low[:4] = [9,40,7,18], [57,3,34,11], [4,8,60,24]
        base_tick = rng.randrange(2**22) * 256
        for i, mask in enumerate(keys):
            tick = base_tick + i * 256 + t_low[i]
            a = (rng.getrandbits(32) & ~255) | a_low[i]
            b = (rng.getrandbits(32) & ~255) | b_low[i]
            frames.append((tick, mask, a, b))
        yield state, pixels, frames


def verify(row, code, *, hidden=True, seed=None):
    if not row["id"].startswith("v2."):
        result = legacy.verify(row, code, hidden=hidden, seed=seed)
        return {**result, "functional": result["functional_pass"], "error": result.get("error")}
    count = 0
    try:
        for state, pixels, series in tapes(hidden, seed):
            observed_state, observed_pixels, stack = bytearray(state), bytes(pixels), None
            for tick, keys, a, b in series:
                # The host supplies input A/B before the frame to both implementations.
                struct.pack_into("<II", state, 0, a, b)
                struct.pack_into("<II", observed_state, 0, a, b)
                expected(row, state, pixels, tick, keys)
                observed = run_frame(code, bytes(observed_state), tick, keys, observed_pixels,
                                     stack=stack, fuel=100_000, timeout_us=150_000)
                count += 1
                if observed.status or observed.state != state or observed.pixels != pixels:
                    return dict(functional_pass=False,functional=False,frames=count,
                                error="state, pixels or frame status differs")
                observed_state, observed_pixels, stack = bytearray(observed.state), observed.pixels, observed.stack
    except ValueError as exc:
        return dict(functional_pass=False,functional=False,frames=count,error=str(exc))
    return dict(functional_pass=True,functional=True,frames=count,error=None)
