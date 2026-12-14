"""Fresh water-balance demo, with only the frozen user's responses and data."""
from contextlib import contextmanager
import gzip
import hashlib
import json

from experiments.native_modality_v14.machine.transport import restore, save
from experiments.native_modality_v14.study.guest import ok, one, select
from .oracle import DEMO, signature, step
from .run import acquire, elapsed, stats


def _numbers(values):
    return " ".join(map(str, values))


def _type(t, line):
    rows = t.type_line(line)
    assert one(rows, "DONE")[0] == 0, (line, rows[-8:])
    return rows


def _request(t, prompt, target):
    before = stats(t)
    start = len(t.transcript)
    lines = _type(t, "/plan " + prompt)
    first = one(lines, "PROPOSE")
    replies = []
    while select(lines, "ASK15"):
        assert len(replies) < 3, lines[-8:]
        a, b, key, acc = one(lines, "ASK15")
        answer = step(target, (a, b, key), acc)
        replies.append(answer)
        lines = _type(t, f"/reply {answer}")
    offer = one(lines, "OFFER")
    style, event, left, right = one(lines, "VIEW15")
    lines = _type(t, "/keep")
    duration = elapsed(t, start)
    assert one(lines, "LIVE") == offer
    assert signature(offer, DEMO["tables"]) == signature(target, DEMO["tables"]), offer
    assert [left,right] == offer[:2], (offer, left, right)
    after = stats(t)
    assert after["forwards"] == before["forwards"] + 1
    assert after["answers"] - before["answers"] == len(replies)
    request = dict(prompt=prompt, first=first, installed=offer, style=style, event=event,
                   handles=[left,right], replies=replies, keyboard_to_live_ms=duration,
                   work={k:after[k]-before[k] for k in after})
    return request, lines


def garden(factory, out):
    """Cold generation and cold restore, each in a different guest process."""
    a, b, c, d = DEMO["tables"]
    orig, edited = DEMO["expected"], DEMO["edit_expected"]
    events, frames, boots, keyboard = [], [], [], []

    @contextmanager
    def session(name):
        with factory() as t:
            try:
                boots.append(t.boot_ns / 1e6)
                yield t
            finally:
                with gzip.open(out / (name + ".json.gz"), "wt") as f:
                    json.dump(t.transcript, f, separators=(",",":"))
                keyboard.extend(r["line"] for r in t.transcript if r["direction"] == "keyboard")

    def frame(t):
        name = f"garden-{len(frames)+1:02}.ppm"
        t.shot(out / name)
        frames.append(name)

    def verify(t, rows, action, expected, version, forwards):
        event = one(rows, "RESULT15")
        assert event[:5] == [0,0,expected,version,forwards], (action,event,expected)
        cycles, = one(rows, "TIME15")
        events.append(dict(action=action, total=expected, version=version, forwards=forwards,
                           cumulative_calls=event[5], update_us=1000 * cycles / t.cycles_per_ms))

    with session("garden") as t:
        _, acquisition = acquire(t)
        ok(t, "/mode 4")
        _type(t, "/table 0 1 1 1")
        for row in a:
            _type(t, "/row 0 " + _numbers(row))
        frame(t)
        first, lines = _request(t, DEMO["prompts"][0], DEMO["plan"])
        verify(t, lines, "initial", orig[0], 4, 1)
        frame(t)
        lines = _type(t, "/row 0 " + _numbers(b[-1]))
        verify(t, lines, "append", orig[1], 5, 1)
        lines = _type(t, "/edit 0 " + _numbers(c[0]))
        verify(t, lines, "correct_data", orig[2], 6, 1)
        frame(t)
        changed, lines = _request(t, DEMO["edit_prompt"], DEMO["edit_plan"])
        verify(t, lines, "change_rule", edited[2], 6, 2)
        assert select(ok(t, "/export 0"), "ENTRY") == c
        verify(t, _type(t, "/undo"), "undo", orig[2], 6, 2)
        verify(t, _type(t, "/undo"), "redo", edited[2], 6, 2)
        frame(t)
        costs = stats(t)
        i = len(t.transcript)
        blob = save(t)
        save_ms = elapsed(t, i)
        (out / "garden.bin").write_bytes(blob)

    with session("garden-restore") as t:
        i = len(t.transcript)
        lines = restore(t, (out / "garden.bin").read_bytes())
        restore_ms = elapsed(t, i)
        assert one(lines, "DONE")[0] == 0
        assert one(lines, "RESTORED")[0] == 3
        verify(t, lines, "restore", edited[2], 6, 0)
        frame(t)
        assert select(ok(t, "/export 0"), "ENTRY") == c
        lines = _type(t, "/row 0 " + _numbers(d[-1]))
        verify(t, lines, "append_excluded", edited[3], 7, 0)
        assert select(ok(t, "/export 0"), "ENTRY") == d
        # A visible value change also tests that the event recomputed.
        row = [*d[-1][:2],1]
        lines = _type(t, "/edit 4 " + _numbers(row))
        expected = step(DEMO["edit_plan"], row, edited[2])
        verify(t, lines, "include_last_bed", expected, 8, 0)
        verify(t, _type(t, "/refresh"), "refresh", expected, 8, 0)
        frame(t)
        assert select(ok(t, "/export 0"), "ENTRY") == d[:-1] + [row]
        restored = stats(t)
        assert restored["forwards"] == restored["answers"] == 0
        assert all(int(r["line"].split()[5]) == 0 for r in t.transcript
                   if r["direction"] == "guest" and r["line"].startswith("DONE "))

    return dict(acquisition=acquisition, initial=first, modification=changed,
                events=events, frames=frames, boot_ms=boots,
                keyboard_lines=len(keyboard), keyboard_chars=sum(len(s)+1 for s in keyboard),
                save_ms=save_ms, restore_ms=restore_ms, before_save=costs, after_restore=restored,
                checkpoint_bytes=len(blob), checkpoint_sha256=hashlib.sha256(blob).hexdigest())
