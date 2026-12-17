"""Run against the actual guest with a fresh disposable disk."""
import json
import sys
from pathlib import Path
from threading import Event

from ...native_modality_v25.guest.smoke import graph, reject, transact
from ...native_modality_v25.wire import MAX, Refused, ascii_words, row_words, pack
from ..observe import Scope, changes, directory
from ..transaction import Draft, Superseded, Ticket
from ..wire import Machine


def exercise(elf: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=False)
    with Machine(elf, out / "check.raw", 202612) as m:
        blank = m.state()
        assert blank["rows"] == [] and blank["receipt"] == 0
        begin = directory(blank, m.workers(0))
        schema = [[11, 911, 2, *ascii_words("Stream", 16)], [11, 834, 1, *ascii_words("Reading", 16)]]
        s = transact(m, schema + [[26, 301], [27, 301, -41], [26, 308], [28, 308, 301]])
        assert s["rows"] == [] and s["cells"] == [{"id": 301, "value": -41}, {"id": 308, "value": -41}]
        assert set(directory(s, m.workers(1), Scope(frozenset({"cells"})))) == {301, 308}
        assert set(changes(begin, directory(s, m.workers(1)))) == {1, 911, 834, 301, 308}
        insert = [24, *row_words(s, ["swale", 8])]
        s = transact(m, [insert, [29, 301], [38, 402, 5, *b"Check the flow."]])
        assert s["rows"] == [["swale", 8]] and len(s["cells"]) == 1
        assert s["objectives"] == [{"id": 402, "mask": 5, "text": "Check the flow."}]
        assert s["receipt"] == 52 and s["committed"] == 2
        reject(m, [2, 1, 52], 2)
        assert m.restart() == s
        reject(m, [1, 1, 52], 2)
        assert m.state()["rows"] == [["swale", 8]]
        s = transact(m, [[25, -1, *row_words(s, ["swale", -9])]])
        assert s["rows"] == [["swale", -9]]
        s = transact(m, graph(63, 0, (1, 834), (2, 3), (9, 0)) +
                     [[39, 63, *ascii_words("Triple", 16)], [15, 63, 1, 1]])
        assert s["functions"][0]["name"] == "Triple" and s["result"] == -27
        m.request([1, 4, 859])
        preview = m.state()
        reject(m, [38, 4, 859, 401, 1, 65, 31], 1)
        assert m.state() == preview
        reject(m, [25, 4, 859, -1, *ascii_words("partial", 16)], 1)
        assert m.state() == preview
        reject(m, [24, 4, 859, *row_words(s, ["over", MAX])], 6)
        assert m.state() == preview
        ops = graph(64, 0, (1, 834))
        for seq, (op, *args) in enumerate(ops):
            m.request([op+seq*256, 4, 859, *args])
        preview = m.state()
        reject(m, [39+len(ops)*256, 4, 859, 64, *ascii_words("Triple",16)], 2)
        assert m.state() == preview
        assert m.request([3, 4, 859]) == s
        s = transact(m, [insert])
        assert s["result"] == 24 and s["rows"] == [["swale", -9], ["swale", 8]]
        assert m.restart() == s
        for op, args, expected in [(8, [4, 9], -5), (14, [4, 9], 0), (15, [1, -3], 1),
                                   (18, [0, 7, 11], 11), (19, [-17], 17)]:
            answer, fuel = m.immediate([31, 5, 0, op, *args])
            assert answer == expected and 0 < fuel <= 128
        try:
            m.immediate([31, 5, 0, 10, 3, 0])
        except Refused as exc:
            assert exc.status == 9
        else:
            raise AssertionError("Division by zero accepted")
        for job in ([201, 7, 1, 8, 2], [202, 9, 7, -3, 1]):
            m.immediate([32, 5, 0, *job])
        for op, target in [(33, 201), (34, 201), (33, 202)]:
            m.immediate([op, 5, 0, target])
        a, b = m.workers(5)
        assert (a.phase, a.value, b.phase, b.value) == ("suspended", 9, "done", -21)
        m.immediate([35, 5, 0, 201])
        m.immediate([33, 5, 0, 201])
        a, other = m.workers(5)
        assert other == b and a.value == 17 and a.completed == 2
        m.immediate([32, 5, 0, 202, 7, MAX, 1, 1])
        m.immediate([33, 5, 0, 202])
        assert m.workers(5)[1].error == 6 and m.workers(5)[0] == a
        m.immediate([32, 5, 0, 202, 7, 0, 1, 2])
        m.immediate([36, 5, 0, 202])
        assert m.workers(5)[1].phase == "cancelled" and m.state() == s
        undone = m.request([4, 5, 0])
        assert undone["rows"] == [["swale", -9]] and undone["result"] == -27
        assert m.restart() == undone
        ticket = Ticket(6, 739)
        pending = Draft(m, ticket, Event())
        pending.stage(insert)
        # Send commit but deliberately lose the response, not the disk.
        m.socket.sendall(pack([2, 6, 739]))
        if not m.socket.recv(1):
            raise AssertionError("Guest did not begin sending the receipt")
        observed = m.restart()
        assert ticket.matches(observed) and observed["rows"] == [["swale", -9], ["swale", 8]]
        try:
            Draft(m, ticket, Event()).stage(insert)
        except Superseded:
            assert m.state() == observed
        else:
            raise AssertionError("Lost reply duplicated a record")
        fresh = Draft(m, Ticket(7, 741), Event())
        fresh.stage(insert)
        assert fresh.commit()["rows"] == [["swale", -9], ["swale", 8], ["swale", 8]]
        receipt = {"revision": undone["revision"], "workers": [a.value, b.value],
                   "rows": undone["rows"], "result": undone["result"], "clock": m.diagnostics(),
                   "lost_reply_revision": observed["revision"], "intentional_repeat": m.state()["revision"]}
        (out / "receipt.json").write_text(json.dumps(receipt, sort_keys=True) + "\n")
        print(receipt)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Verification requires assertions")
    exercise(Path(sys.argv[1]), Path(sys.argv[2]))
