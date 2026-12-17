import os
import secrets
import threading
import unittest
from unittest.mock import patch

from ..native_modality_v24 import service
from .decision import Decision
from .events import Event, Wake, react
from .fixture_service import Fixture
from .interactive import Interactive
from .session import render
from .service import Scorer
from .transaction import Draft, Superseded, Ticket, Uncertain
from .wire import Worker


class Workers:
    def __init__(self):
        self.lock = threading.RLock()
        self.revision = 8
        self.values = [3,9]
        self.actions = []

    def state(self):
        return {"objectives":[{"id":401, "mask":8, "text":"Test"}], "revision":self.revision, "tx":0}

    def workers(self, revision):
        return tuple(Worker(h,"ready",2,0,x,0,0,7,1) for h,x in enumerate(self.values,201))

    def immediate(self, words):
        self.actions.append(words)


class SessionTests(unittest.TestCase):
    def test_scoped_followup_and_unrelated_question(self):
        class Workspace(Workers):
            def state(self):
                return dict(super().state(),title="",columns=[],rows=[],functions=[],cells=[])

        class Scope:
            def __init__(self, selection):
                self.selection = selection

            def choose(self, messages, choices, cancelled):
                return {"scores":[10 if i == self.selection else 0 for i in range(len(choices))]}

        for selected in (0, 1):
            policy = Decision(Scope(selected), threading.Event())
            request = Interactive(Workspace(), policy, "What about the second one?", Ticket(8,44),
                                  ("Record 432 in cobalt.", "Check 763 in amber."))
            request.scope_history()
            self.assertNotIn("amber",request.evidence())
            self.assertNotIn(763,request.numbers)
            self.assertEqual("cobalt" in request.words, selected == 1)
            self.assertEqual(432 in request.numbers, selected == 1)
            self.assertEqual("cobalt" in request.evidence(), selected == 1)
        self.assertEqual(render({"id":-1,"record":["",0]}),"Record 1: (empty) · 0")
        self.assertEqual(render({"name":"A","value":None}),"A: no result yet")
        overview = {"count":0, "memory":[{"id":301,"value":37}], "functions":[], "standing":[]}
        self.assertIn("Saved values: 1.",render({"saved":overview}))

    def test_bad_readback_cannot_reopen_or_repeat_commit(self):
        requests = []

        class BadReadback:
            lock = threading.RLock()

            def state(self):
                return {"revision":8, "tx":42}

            def request(self, words):
                requests.append(words)
                raise ValueError("truncated guest frame")

        draft = Draft(BadReadback(),Ticket(8,42),threading.Event())
        draft.open = True
        draft.actions.append([24,17])
        with self.assertRaises(Uncertain):
            draft.commit()
        draft.abort()
        with self.assertRaises(Superseded):
            draft.commit()
        self.assertEqual(requests,[[2,8,42]])

    def test_idle_socket_closed_only_reissues_inference(self):
        with patch.dict(os.environ,REFLEX_LIVE_KEY=secrets.token_hex(32)):
            provider = Fixture()
            with service.Server(provider, 0) as server:
                thread = threading.Thread(target=server.serve_forever,daemon=True)
                thread.start()
                remote = Scorer(server.server_address[1])
                try:
                    remote.connect()
                    remote.sock.shutdown(2)
                    messages = [{"role":"system","content":"Choose."},{"role":"user","content":"Question"}]
                    result = remote.choose(messages, ["Answer", "Ask"], threading.Event())
                    self.assertTrue(result["reconnected"])
                    self.assertEqual(result["index"],0)
                    second = remote.choose(messages, ["Answer", "Ask for clarification"], threading.Event())
                    self.assertEqual(second["index"],1)
                finally:
                    remote.cancel()
                    server.shutdown()
                    thread.join(3)

    def test_stale_worker_value_refuses_grant(self):
        machine = Workers()

        class Change:
            def choose(self, messages, choices, cancelled):
                if len(choices) == 2:
                    machine.values[0] += 1
                    return {"scores":[1,0]}
                return {"scores":[0,0,0,1,0]}

        with self.assertRaises(Superseded):
            react(machine, Decision(Change(), threading.Event()), 401, Event(Wake.TIMER,2),1,"idle")
        self.assertEqual(machine.actions,[])

    def test_wake_cannot_be_inherited_by_replacement_objective(self):
        machine = Workers()
        with self.assertRaises(Superseded):
            react(machine, Decision(Fixture(), threading.Event()), 401,
                  Event(Wake.TIMER,2,owner="Prior instruction"), 1,"idle")
        self.assertEqual(machine.actions,[])
