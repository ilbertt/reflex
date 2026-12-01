"""Replay mechanics on saved images. Program text and assemblers are unnecessary here."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import re
import struct

from frame import FrameFault, run_frame

ROOT = Path(__file__).resolve().parent


def u32(data, offset):
    return struct.unpack_from("<I", data, offset)[0]


def word(frame, offset):
    return struct.unpack_from("<i", frame.state, offset)[0]


def pixel(frame, x, y):
    return u32(frame.pixels, 4 * (160 * y + x)) & 0xFFFFFF


def check(condition, message):
    if not condition:
        raise AssertionError(message)


class Tape:
    def __init__(self, code):
        self.code = code
        self.frame = None
        self.n = 0
        self.digest = hashlib.sha256()

    def step(self, keys=0):
        f = self.frame
        check(f is None or f.status == 0, "frame requested after exit")
        self.frame = run_frame(self.code, f.state if f else bytes(65536),
                               self.n * 1000 // 60, keys, f.pixels if f else None,
                               stack=f.stack if f else None)
        self.n += 1
        f = self.frame
        self.digest.update(bytes([keys, f.status]))
        self.digest.update(f.pixels)
        self.digest.update(f.state)
        return f

    def seed(self, entries):
        state = bytearray(self.frame.state)
        for offset, value in entries.items():
            struct.pack_into("<i", state, offset, value)
        self.frame = replace(self.frame, state=bytes(state))


def arkanoid(t):
    f = t.step()
    before = [word(f, 64 + i * 4) for i in range(50)]
    check(all(before) and pixel(f, 4, 12) != 0x101420, "first brick absent")
    # Put the moving ball in the first brick; all occupancy and graphics come
    # from normal program initialization. No score, brick or renderer is edited.
    t.seed({8: 8 * 256, 12: 12 * 256, 16: 256, 20: 0})
    f = t.step()
    after = [word(f, 64 + i * 4) for i in range(50)]
    check(after == [0] + before[1:] and word(f, 16) == -256 and pixel(f, 4, 12) == 0x101420,
          "brick was not individually removed from arena and display on collision")
    t.seed({8: 84 * 256, 12: 104 * 256, 16: 0, 20: 512})
    bounce = t.step()
    check(word(bounce, 20) == -512 and word(bounce, 16) == 96, "paddle bounce missing")
    t.seed({8: 112 * 256, 12: 104 * 256, 16: 0, 20: 512})
    miss = t.step()
    check(word(miss, 20) == 512, "ball bounces outside paddle")
    return dict(precondition="seeded ball trajectories after normal first frame",
                bricks_before=sum(bool(v) for v in before), bricks_after=sum(bool(v) for v in after),
                paddle_hit_vy=word(bounce, 20), paddle_miss_vy=word(miss, 20))


def snake(t):
    first = t.step()
    food = (word(first, 28), word(first, 32))
    eaten = None
    for _ in range(79):
        prev = t.frame
        f = t.step()
        if f.status:
            break
        head = word(f, 64 + 4 * word(f, 4))
        if (head & 255, head >> 8) == food and eaten is None:
            old_length = (word(prev, 4) - word(prev, 8)) % 1024 + 1
            new_length = (word(f, 4) - word(f, 8)) % 1024 + 1
            next_food = (word(f, 28), word(f, 32))
            check(new_length == old_length + 1 == 5 and next_food != food, "eating failed to grow snake")
            check(pixel(f, 4 * food[0], 4 * food[1]) == 0xAAFF44 and
                  pixel(f, 4 * next_food[0], 4 * next_food[1]) == 0xFF4433,
                  "head or replacement food missing on screen")
            eaten = t.n - 1
    head = word(t.frame, 64 + 4 * word(t.frame, 4))
    check(eaten is not None and t.frame.status == 1 and (head & 255) == 39 and t.n == 80,
          "right wall did not terminate the game on the next movement")
    return dict(precondition="clean boot, 80 rightward idle frames", eating_frame=eaten,
                segment_counts=[4, 5], last_legal_head_x=head & 255, wall_exit_frame=t.n - 1)


def flappy_bird(t):
    base = t.step()
    flap, held, released = t.step(16), t.step(16), t.step()
    check(word(flap, 8) == -525 and word(held, 8) == -515 and word(released, 8) == -492,
          "flap, held button or release velocity incorrect")
    check(word(flap, 4) < word(base, 4) and pixel(flap, 36, (word(flap, 4) >> 8) + 2) == 0xFFD64F,
          "rising bird missing")
    for _ in range(100):
        prev = t.frame
        f = t.step()
        if word(f, 12) > word(prev, 12):
            check((word(f, 4), word(f, 8), word(f, 12)) ==
                  (word(base, 4), word(base, 8), word(base, 12)), "collision failed to reset flight")
            check(pixel(f, 36, (word(f, 4) >> 8) + 2) == 0xFFD64F, "reset bird missing")
            break
    else:
        raise AssertionError("no reset in idle flight after flap")
    return dict(precondition="clean boot and rising-edge action", velocities=[-525, -515, -492],
                reset_frame=t.n - 1, bird_y_before_reset=word(prev, 4) >> 8,
                bird_y_after_reset=word(f, 4) >> 8)


def falling_sand(t):
    t.step(2)
    f = t.step(2)
    x, y = word(f, 4), word(f, 8)
    def cell(frame, cy):
        return word(frame, 64 + (80 * cy + x) * 4)
    check(all(cell(f, yy) == 0 for yy in range(60)), "expected an empty deposition column")
    f = t.step(16)
    grain = cell(f, y + 1)
    check(grain != 0 and not cell(f, y), "grain failed to appear and fall after action")
    for cy in range(y + 2, 60):
        f = t.step()
        check(cell(f, cy) == grain and not cell(f, cy - 1), f"grain did not descend to {cy}")
        check(pixel(f, 2 * x, 2 * cy) == (0xC09020 + 0x101800 * grain) & 0xffffff,
              "falling grain pixel disagrees with arena")
    for _ in range(3):
        check(cell(t.step(), 59) == grain, "grain should accumulate at floor")
    return dict(precondition="clean boot, move right twice, deposit once, then idle",
                brush=[x, y], first_grain_row=y + 1, settled_row=59, retained_frames=3)


def fractal_color(cx, cy):
    zr = zi = 0
    for n in range(32):
        xx, yy = zr * zr, zi * zi
        if xx + yy > 4 * 1024 * 1024:
            return n * 0x030303
        zr, zi = ((xx - yy) >> 10) + cx, ((2 * zr * zi) >> 10) + cy
    return 0


def mandelbrot(t):
    origins = [(-2048, -1200), (-2008, -1200), (-2008, -1240), (-2048, -1200)]
    checked = 0
    for keys, (left, top) in zip([0, 2, 4, 1 | 8], origins):
        frame = t.step(keys)
        for y in range(120):
            for x in range(160):
                check(pixel(frame, x, y) == fractal_color(left + x * 20, top + y * 20),
                      f"incorrect escape-time pixel at {x},{y} after input {keys}")
                checked += 1
    return dict(precondition="clean boot, right, up, then left+down", frame_origins=origins,
                compared_pixels=checked, iteration_cap=32, fixed_point_scale=1024)


GOLDEN = dict(arkanoid=arkanoid, snake=snake, flappy_bird=flappy_bird,
              falling_sand=falling_sand, mandelbrot=mandelbrot)


def evaluate(code, oracle):
    tape = Tape(code)
    try:
        details = oracle(tape)
        return dict(passed=True, frames=tape.n, details=details,
                    trace_sha256=tape.digest.hexdigest())
    except (AssertionError, FrameFault) as e:
        return dict(passed=False, frames=tape.n, failure=str(e),
                    trace_sha256=tape.digest.hexdigest())


def evaluate_pair(directory, oracle):
    outcomes = {key: evaluate((directory / filename).read_bytes(), oracle)
                for key, filename in [("original", "upstream.bin"), ("abi", "program.bin")]}
    outcomes["trace_agreement"] = outcomes["original"]["trace_sha256"] == outcomes["abi"]["trace_sha256"]
    return outcomes


def evaluate_generation(path, artifacts):
    """Reassemble untouched completions, preserve errors and match goldens by exact source."""
    from convert import convert
    from kernel import Rejected, _encode
    from reference import assemble
    row = json.loads(path.read_text())
    source = row.get("source", "")
    lines = source.strip().splitlines()
    result = dict(request=row["request"], completion_tokens=row.get("completion_tokens"),
                  hit_token_limit=row.get("completion_tokens") == row.get("max_tokens"),
                  source_sha256=hashlib.sha256(source.encode()).hexdigest(),
                  final_source_line=lines[-1] if lines else None,
                  unrolled_arena_constant_stores=sum(bool(re.fullmatch(
                      r"mov dword \[rbp(?:\+\d+)?\],-?\d+", line)) for line in lines))
    family = next((name for name in GOLDEN if (artifacts / name / "source.uasm").read_text() == source), None)
    result["exact_upstream_source"] = family
    for pipeline, compile_code in (("original", assemble), ("abi", lambda src: _encode(convert(src)))):
        try:
            code = compile_code(source)
        except (ValueError, UnicodeError, Rejected) as error:
            result[pipeline] = dict(passed=False, assembled=False, frames=0, error=str(error))
            continue
        outcome = evaluate(code, GOLDEN[family]) if family else dict(passed=None,
                reason="layout differs from known fixtures; no applicable mechanics oracle")
        result[pipeline] = dict(assembled=True, **outcome)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--out", type=Path, default=ROOT / "results/mechanics.json")
    parser.add_argument("--generations", type=Path, default=ROOT / "results/generations")
    args = parser.parse_args()
    golden = {name: evaluate_pair(args.artifacts / name, oracle) for name, oracle in GOLDEN.items()}
    generations = {p.stem: evaluate_generation(p, args.artifacts)
                   for p in sorted(args.generations.glob("*.json"))}
    args.out.write_text(json.dumps({"golden": golden, "generations": generations}, indent=2) + "\n")
    for name, r in golden.items():
        print(name, r["original"]["passed"], r["abi"]["passed"], r["trace_agreement"])
    for name, row in generations.items():
        print("model", name, row["original"]["passed"], row["abi"]["passed"])
    return int(any(not (r["original"]["passed"] and r["abi"]["passed"] and r["trace_agreement"])
                   for r in golden.values()))


if __name__ == "__main__":
    raise SystemExit(main())
