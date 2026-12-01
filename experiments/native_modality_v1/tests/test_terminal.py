import builtins
import hashlib
import json
import stat
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import terminal
from native_path import wire


# Numeric application: pixel(0,0) = A + B + key mask.
WORDS = [64,513,1,101,801,1,80,112,133,160,161,256,2,80,112,133,160,161,264,
         2,80,93,1,112,143,160,161,256,80,6,80,80,37,65]


class FakeEngine:
    def __init__(self, words=WORDS, stop="commit"):
        self.calls = []
        self.words, self.stop = words, stop

    def generate(self, prompts, max_tokens, *, constrained):
        self.calls.append((prompts, max_tokens, constrained))
        return [dict(ids=self.words, stop_reason=self.stop, passes=len(self.words))]


def test_install_and_replay_without_model(tmp_path, monkeypatch):
    from tokenizers import Tokenizer
    import convert
    def forbidden(*args, **kwargs):
        raise AssertionError("an application was reconstructed via text or model reloading")
    engine = FakeEngine()
    monkeypatch.setattr(terminal, "load_engine", lambda b,a: engine)
    monkeypatch.setattr(Tokenizer, "decode", forbidden)
    monkeypatch.setattr(convert, "convert", forbidden)
    db, initial, replay = tmp_path/"db.sqlite", tmp_path/"new", tmp_path/"replay"
    prompt = "Sum A, B and the key mask; paint pixel (0,0)."
    terminal.main(["--prompt", prompt, "--backbone", "model", "--adapter", "adapter",
                   "--db", str(db), "--artifact-dir", str(initial), "--a", "7", "--b", "3",
                   "--steps", "2", "--keys", "0,2"])
    assert engine.calls == [([prompt],256,True)]
    attempt = json.loads((initial/"attempt.json").read_text())
    assert attempt["installed"] and attempt["generation"]["ids"] == WORDS
    assert wire.symbols((initial/"program.rabi").read_bytes()) == WORDS
    assert attempt["code_sha256"] == hashlib.sha256((initial/"program.bin").read_bytes()).hexdigest()
    assert attempt["link"]["instructions"] == 7
    ticket = initial/"app.ticket"
    assert stat.S_IMODE(ticket.stat().st_mode) == 0o600 and ticket.stat().st_size == 24
    frames = [json.loads(v) for v in (initial/"frames.jsonl").read_text().splitlines()]
    assert [f["pixel_0_0"] for f in frames] == [10,12]
    from PIL import Image
    with Image.open(initial/frames[-1]["png"]) as screenshot:
        assert screenshot.size == (160,120) and screenshot.getpixel((0,0)) == (0,0,12)
    monkeypatch.setattr(terminal, "load_engine", forbidden)
    monkeypatch.setattr(terminal.kernel_adapter, "load_bridge", forbidden)
    terminal.main(["--resume", str(ticket), "--db", str(db), "--artifact-dir", str(replay),
                   "--steps", "1", "--keys", "16"])
    frames = [json.loads(v) for v in (replay/"frames.jsonl").read_text().splitlines()]
    assert [(f["frame"], f["pixel_0_0"]) for f in frames] == [(2,26)]
    assert json.loads((replay/"resume.json").read_text())["model_loaded"] is False
    s = terminal.Session(db)
    s.resume(ticket)
    assert s.read(1,0,8) == bytes.fromhex("0700000003000000") and s.pixel(0,0) == 26


@pytest.mark.parametrize(("words","stop","message"), [([64,513], "length", "without committing"),
                                                      ([64,513,0,65], "commit", "refused installation")])
def test_failed_attempt_persists_ids_without_ticket(tmp_path, monkeypatch, words, stop, message):
    monkeypatch.setattr(terminal, "load_engine", lambda b,a: FakeEngine(words,stop))
    with pytest.raises(ValueError, match=message):
        terminal.main(["--prompt", "test", "--db", str(tmp_path/"db"),
                       "--artifact-dir", str(tmp_path/"bad")])
    failure = json.loads((tmp_path/"bad/attempt.json").read_text())
    assert not failure["installed"] and failure["generation"]["ids"] == words
    assert not (tmp_path/"bad/app.ticket").exists()


def test_interactive_edit_is_not_regeneration(tmp_path, monkeypatch, capsys):
    engine = FakeEngine()
    monkeypatch.setattr(terminal, "load_engine", lambda b,a: engine)
    lines = iter(["my handcrafted request", "modify add seven", "step 1", "pixel 0 0", "read 0 4", "quit"])
    monkeypatch.setattr(builtins, "input", lambda prompt: next(lines))
    terminal.main(["--db", str(tmp_path/"db"), "--artifact-dir", str(tmp_path/"repl"),"--a","2","--b","3"])
    assert len(engine.calls) == 1
    output = capsys.readouterr().out
    assert terminal.EDIT_MESSAGE in output and "0x00000006" in output and "02 00 00 00" in output


def test_key_tape_bounds():
    assert terminal.key_tape("0x10", 2) == [16,16]
    assert terminal.key_tape("1,2,4", None) == [1,2,4]
    with pytest.raises(ValueError):
        terminal.key_tape("1,2,4", 2)
    with pytest.raises(ValueError):
        terminal.key_tape("32", 1)


def test_versioned_edit_changes_only_one_granted_word(tmp_path, monkeypatch):
    from edit_control import Edit, READ, WRITE
    app = FakeEngine()
    editor = FakeEngine(Edit(WRITE,0,9).words())
    engines = {"constructor": app, "editor": editor}
    monkeypatch.setattr(terminal, "load_engine", lambda b,a: engines[a])
    db, initial = tmp_path/"db", tmp_path/"app"
    terminal.main(["--db",str(db),"--prompt","sum","--backbone","base","--adapter","constructor",
                   "--artifact-dir",str(initial),"--a","7","--b","3","--steps","1",
                   "--writable-offset","0","--writable-bytes","4"])
    args = ["--db",str(db),"--resume",str(initial/"app.ticket"),"--backbone","base","--edit-adapter","editor"]
    def request(folder, revision, text, n=0):
        terminal.main([*args,"--artifact-dir",str(tmp_path/folder),"--expect-version",str(revision),
                       "--edit-request",text,"--steps",str(n)])
    request("written",2,"Set A to nine",1)
    record = json.loads((tmp_path/"written/edits.jsonl").read_text())["result"]
    assert (record["before"],record["after"],record["expected_version"],record["version"]) == (7,9,2,3)
    assert json.loads((tmp_path/"written/frames.jsonl").read_text())["pixel_0_0"] == 12
    with pytest.raises(ValueError,match="state command failed"):
        request("stale",2,"Set A again")
    assert len(editor.calls) == 1
    editor.words = Edit(WRITE,4,0).words()
    with pytest.raises(ValueError,match="state command failed"):
        request("denied",4,"Reset B")
    editor.words = Edit(READ,4).words()
    request("read",4,"Read B")
    read = json.loads((tmp_path/"read/edits.jsonl").read_text())["result"]
    assert read["after"] == 3 and read["ok"] and not read["applied"]
