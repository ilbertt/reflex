"""Freestanding protection and serial-transaction tests. Fixture is a separate ELF."""
import argparse
import json
from pathlib import Path
import struct
import zlib

from experiments.native_modality_v14.machine.transport import Terminal, restore, save


def select(rows, tag):
    return [list(map(int, row.split()[1:])) for row in rows if row.startswith(tag+" ")]


def run(image, out, fixture):
    checks = []
    with Terminal(image) as t:
        def check(name, passed):
            checks.append({"name": name, "passed": bool(passed)})
            if not passed:
                raise AssertionError((name, t.transcript[-8:]))

        def cmd(text, code=0):
            rows = t.request(text)
            check(f"{text} -> {code}", select(rows, "DONE")[0][0] == code)
            return rows

        def acquire(text, last=False, conflict=False):
            rows = cmd(text)
            while q := select(rows, "QUESTION"):
                _, x, y, acc, prior, kind, nxt = q[0]
                value = x + (prior if last else y)
                if kind:
                    value = nxt + ((value if kind == 2 else prior) if last else y)
                rows = cmd(f"/answer {value}")
            check("ready for confirmation", select(rows, "READY"))
            rows = cmd("/confirm", 7 if conflict else 0)
            check("edit decision", select(rows, "EDIT_REJECTED" if conflict else "INSTALL"))
            return rows

        try:
            rows = cmd("/inspect")
            check("initially empty", all(s[1:] == [0,0,0,0] for s in select(rows, "STATE")))
            rows = cmd("/test")
            check("protected workspace", select(rows, "WORKSPACE_CHECK") == [[236,236]])
            check("CPL3 write and read faults, NX, W^X, bad opcode, watchdog, page reset",
                  select(rows,"TEST") == [[7,5,5,5,5,7,21,3,6,2,9]])
            check("model and object isolation", select(rows, "WORKSPACE_PROTECTION") == [[7,7,7,5]])
            check("protected model pages", select(rows, "PAGES")[0][2:] == [0,1,1,9,9,9,11])
            cmd("/table 0 2 3 4")
            cmd("/row 0 -99 123 0")
            cmd("/row 0 20 -1 0", 1)
            cmd("/row 0 20 1 -1", 1)
            cmd("/table 0 1 1 1", 2)
            cmd("/import 0 2 2 3 4 2")
            cmd("/entry 0 1 2 3")
            cmd("/commit-table 0", 1)
            check("uncommitted data invisible", select(cmd("/export 0"), "ENTRY") == [[-99,123,0]])
            cmd("/abort-table 0")
            cmd("/import 0 2 2 3 4 2")
            cmd("/entry 0 2 4 1")
            cmd("/entry 0 3 5 1")
            cmd("/commit-table 0")
            cmd("/import 0 2 2 3 4 1", 2)
            cmd("/import 0 3 2 3 4 65", 5)
            cmd("/project 0 0 0 2")
            cmd("/put 0 99", 2)
            cmd("/project 0 1 0 3", 4)
            cmd("/load 999999999 0", 1)
            cmd("/block aa", 2)
            if fixture:
                cmd("/discover 0")
                acquire("fixture-pair")
                cmd("/use 1")
                acquire("fixture-link")
                cmd("/bind 0 0 1 -1 0 0")
                cmd("/eval 0", 2)
                cmd("/accept 0 42", 7)
                cmd("/accept 0 4")
                cmd("/onappend 0")
                cmd("/use 0")
                cmd("/revoke", 2)
                rows = acquire("/replace fixture-one", last=True, conflict=True)
                check("live dependent blocked update", select(rows, "OP_RECHECK")[0][1] == 2)
                check("rejected update left slot intact", select(cmd("/run 7 3"), "RESULT")[0][3] == 10)
                cmd("/use 1")
                check("counterexample retained", select(cmd("/memory"), "COUNTEREXAMPLE"))
                cmd("/use 0")
                rows = acquire("/replace fixture-pair")
                check("successful edit propagated", select(rows, "OP_RECHECK")[0][1] == 0 and
                      select(rows, "CELL_RECHECK")[0][1] == 0)
                cmd("/rollback")
                rows = cmd("/row 0 14 6 2")
                check("repinned subscription", select(rows, "CELL_EVENT")[0][2:4] == [0,16])
                rows = cmd("/row 0 2147483647 7 1")
                check("overflow leaves committed result", select(rows,"CELL_EVENT")[0][2:6] == [6,0,16,16])
                cmd("/tick 0 150")
                cmd("/row 0 1 1 1")
                check("stale timer rejected", t._line(3).split()[:4] == ["CELL_EVENT","0","3","2"])
                cmd("/use 2")
                acquire("fixture-pair")
                cmd("/put 1 7")
                cmd("/bind 1 1 2 -1 10 0")
                cmd("/accept 1 17")
                rows = acquire("/replace fixture-one", last=True, conflict=True)
                check("cell itself blocked edit", select(rows, "CELL_RECHECK")[0][1] == 2)
                check("dependent cell preserved", select(cmd("/eval 1"), "CELL_RESULT")[0][3] == 17)
            blob = save(t)
            start = f"/load {len(blob)-4} 0"
            cmd(start)
            cmd("/block aa")
            cmd("/restore", 1)
            cmd("/block aa", 2)
            for block in ("0", "gg", "ab"*385):
                cmd(start)
                cmd("/block "+block, 1)
                cmd("/block aa", 2)
            cmd(start)
            cmd("/inspect")
            cmd("/block aa", 2)
            bad = bytes([blob[0]^1])+blob[1:]
            check("CRC mismatch rejected", select(restore(t, bad),"DONE")[0][0] == 1)
            bad = bad[:-4]+struct.pack("<I",zlib.crc32(bad[:-4]))
            check("incompatible schema rejected with valid CRC", select(restore(t, bad),"DONE")[0][0] == 1)
            check("failed restore preserved live state", save(t) == blob)

            def forged(name, offset, value, status):
                payload = bytearray(blob[:-4])
                struct.pack_into("<i",payload,offset,value)
                tampered = bytes(payload)+struct.pack("<I",zlib.crc32(payload))
                result = select(restore(t,tampered),"DONE")[0][0]
                check(name, result == status)
                check(name+" preserved live state", save(t)==blob)

            # V16 format 3 includes a 2048-byte shelf and 32768-byte jobs region after four tables. Deliberately keep the CRC valid.
            table = len(blob)-4-32768-2048-4*(5+64*3)*4
            forged("stale projection",table,900,2)
            forged("negative day in retained row",table+6*4,-1,1)
            forged("impossible row count",table+4,65,2)
            if fixture:
                # The format stores 13 i32 metadata fields, a 1025-byte key
                # padded to 4, 65 i32 code words and 24 i32 evidence words.
                record_size = 13*4+1028+65*4+24*4
                caller = 8+record_size
                forged("stale executable pin",caller+5*4,99,2)
                forged("invented executable dependency",caller+7*4,1,1)
                forged("inconsistent evidence",8+record_size-24*4+7*4,101,2)
                forged("impossible program size",8+13*4+1028,17,1)
                forged("version at signed limit",8+4,2147483647,1)
            cmd("/reset")
            cmd("/export 0", 4)
            check("full state recovered", select(restore(t,blob),"RESTORED") and save(t) == blob)
        finally:
            out.write_text(json.dumps(dict(checks=checks, fixture=fixture, transcript=t.transcript))+"\n")
    print("verified", len(checks), "checks", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--fixture", action="store_true")
    args = p.parse_args()
    run(args.image, args.out, args.fixture)
