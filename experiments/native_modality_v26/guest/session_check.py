"""Fixture-scored worker requests through normal session approval and revalidation."""
import sys
from pathlib import Path
from threading import Event
from unittest.mock import patch

from ..session import Session
from ..transaction import Draft, Superseded, Ticket, Uncertain
from ...native_modality_v25.guest.smoke import transact
from ...native_modality_v25.wire import ascii_words
from ..wire import Machine
from .cycle_check import Fixture


def lost_replies(guest):
    request = guest.request

    def lose_begin(row):
        state = request(row)
        if row[0] == 1:
            raise ConnectionError("Lost begin reply")
        return state

    with patch.object(guest, "request", lose_begin):
        try:
            Draft(guest, Ticket(0, 115), Event()).stage([26, 301])
        except Uncertain:
            assert guest.state()["tx"] == 115
        else:
            raise AssertionError("Lost begin treated as available")
    assert guest.restart()["tx"] == 0
    guest.immediate([32, 0, 0, 201, 7, 4, 7, 3])
    session = Session(guest, Fixture("Manage", "Run one", "201:"))
    session.connected = True
    session.act({"op":"message", "text":"One step now.", "id":125, "base":0})
    session.thread.join(10)
    assert session.status == "preview"
    immediate = guest.immediate

    def lose_grant(row):
        reply = immediate(row)
        if row[0] == 33:
            raise ConnectionError("Lost worker reply")
        return reply

    approval = {"op":"commit","base":0,"id":125}
    with patch.object(guest, "immediate", lose_grant):
        session.act(approval)
    assert session.status == "uncertain" and not session.connected
    try:
        session.act(approval)
    except Uncertain:
        assert guest.workers(0)[0].completed == 1
    else:
        raise AssertionError("Lost grant remained admissible")
    assert guest.restart()["revision"] == 0


def correction(guest):
    class Selection(Fixture):
        def choose(self, messages, choices, cancelled):
            if choices[0].startswith("Independent request"):
                return super().choose(messages, choices, cancelled)
            if self.pending[0] == "Correct":
                assert '"point":-3' in messages[1]["content"]
            return super().choose(messages, choices, cancelled)

    scores = Selection("Correct", "Record 3", "-8", "Finish",
                       "Independent request", "Answer",
                       "Independent request", "Ask for",
                       "Follow up on message 3", "Insert", "23", "Finish")
    session = Session(guest, scores)
    session.connected = True
    session.act({"op":"point","handle":-3})
    for i, text in enumerate(("Actually this level should be -8.", "What can you do?",
                              "Remember 23.", "As the next level.")):
        before = guest.state()
        ticket = {"base":before["revision"],"id":911+i}
        session.act({"op":"message", "text":text, **ticket})
        session.thread.join(10)
        if i in (0,3):
            assert session.status == "preview"
            session.act({"op":"commit", **ticket})
        else:
            assert session.status == "idle" and guest.state() == before
        assert not session.error and session.point is None
    assert not scores.pending
    assert guest.restart()["rows"] == [[0],[0],[-8],[23]]


def verify(image, root):
    root.mkdir(exist_ok=False, parents=True)
    with Machine(image, root/"jobs.raw") as guest:
        lost_replies(guest)
        fixture = Fixture("Manage", "Prepare", "201:", "addition", "literal 4",
                          "literal 7", "2", "Follow up on message 1", "Manage", "Run one", "201:")
        session = Session(guest, fixture)
        session.connected = True
        for i, text in enumerate(("Start at 4 and add 7 for 2 steps.", "One step now.")):
            previous = guest.workers(0)
            session.act({"op":"message", "text":text, "id":i+1, "base":0})
            session.thread.join(10)
            snapshot = session.state()
            assert snapshot["temporary"] and snapshot["status"] == "preview"
            assert guest.workers(0) == previous
            approval = {"op":"commit","base":0,"id":i+1}
            session.act(approval)
            session.act(approval)
            a,b = guest.workers(0)
            assert (a.value,a.completed) == (4+i*7,i) and b == previous[1]
        assert guest.restart()["revision"] == 0
        assert all(w.phase=="empty" for w in guest.workers(0))
        assert not fixture.pending
        transact(guest, [[11,1001,1,*ascii_words("level",16)]])
        request = {"op":"append","base":1,"id":755,"values":["0"]}
        Session(guest).act(request)
        guest.restart()
        restored = Session(guest)
        restored.act(request)
        assert guest.state()["rows"] == [[0]]
        try:
            restored.act(dict(request,values=["2"]))
        except Superseded:
            pass
        else:
            raise AssertionError("Mismatched retry accepted")
        restored.act(dict(request,id=776,base=2))
        assert guest.restart()["rows"] == [[0],[0]]
        one = Session(guest, Fixture("Insert", "17"), review_each=True)
        one.connected = True
        one.act({"op":"message", "text":"Add 17 and 18.", "id":832, "base":3})
        one.thread.join(10)
        assert one.status == "preview" and one.pending[0].startswith("One change")
        assert not one.primary.pending
        assert one.view["rows"] == [[0],[0]]
        assert one.cycle.draft.actions == [[24,17]]
        one.act({"op":"commit","base":3,"id":832})
        assert guest.restart()["rows"] == [[0],[0],[17]]
        correction(guest)
        print("Temporary grants, duplicate approval and cold isolation passed")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Tests require assertions")
    verify(*map(Path,sys.argv[1:]))
