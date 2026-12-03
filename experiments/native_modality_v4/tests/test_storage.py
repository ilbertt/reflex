"""Cross-check isolation, revision binding and model-free persistent events."""
import hashlib
import sqlite3
from contextlib import closing
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest

from experiments.native_modality_v4 import storage as s


def record(name, project="mercury", parent="/inbox", content=b"original\x00content", version=1):
    return dict(name=name, project=project, date="2041", type="note", group="drafts",
                version=version, parent=parent, content=content)


def draft(device, code, input_type=s.FILE, output=s.VOID):
    assert device.step((s.BEGIN, input_type, output)) == (s.OK,)
    for i, row in enumerate(code, 1):
        assert device.step((s.APPEND, *row)) == (s.OK, i)


def save(device, ident, code, output=s.VOID, version=0):
    draft(device, code, output=output)
    assert device.step((s.SAVE, ident, version)) == (s.OK, ident, version + 1)


def files(device):
    return {f["original"]:f for f in device.snapshot() if f["kind"] == "file"}


def layout(device):
    return {key:(n["path"], hashlib.sha256(n["content"]).hexdigest()) for key,n in files(device).items()}


GROUP_PROJECT = [(s.ARG,), (s.ROOT,), (s.ARG,), (s.META,s.PROJECT), (s.CHILD_DIR,), (s.MOVE,)]
GROUP_OBJECT = [(s.ARG,), (s.ROOT,), (s.ARG,), (s.CALL,1), (s.CHILD_DIR,), (s.MOVE,)]


class NativeStorage(unittest.TestCase):
    def setUp(self):
        self.v = s.Storage([record("a"), record("b", project="juno", parent="/cold")], strings=["-", "archive"])

    def test_numeric_only_catalog_and_typed_binding(self):
        for malformed in (b"\x01", "1", {"op":1}, (True,), (1.0,), [1,2], [-1], [1<<40], [4,1,1,1]):
            self.assertEqual(self.v.step(malformed), (s.SYNTAX,))
        abstract = self.v.step((s.CATALOG,))
        self.assertEqual(abstract[0], s.OK)
        self.assertEqual(len(abstract), 2 + abstract[1]*4)
        file = files(self.v)["a"]["id"]
        self.assertEqual(self.v.step((s.READ, file))[2:], tuple(b"original\x00content"))
        fields = self.v.step((s.INSPECT, file))
        self.assertEqual(fields[-1], file)
        self.assertEqual(fields[s.PARENT], files(self.v)["a"]["parent"])
        self.assertEqual(self.v.step((s.READ, 1)), (s.TYPE,))
        self.assertEqual(self.v.step((s.READ, 100000)), (s.HANDLE,))
        self.assertTrue(all(type(w) is int for w in self.v.step((s.STRINGS,))))

    def test_probe_and_persistent_arrival_after_version_change(self):
        v = self.v
        original = layout(v)
        file = files(v)["a"]["id"]
        v.step((s.CATALOG,))
        draft(v, GROUP_PROJECT)
        probe = v.step((s.PROBE, file))
        self.assertEqual(probe[:5], (s.OK, s.VOID, 0, 1, file))
        self.assertEqual(layout(v), original)
        self.assertEqual(v.step((s.SAVE, 7, 0)), (s.OK, 7, 1))
        self.assertEqual(v.step((s.ACTIVATE, 7, 1)), (s.OK, 7, 1))
        self.assertEqual(files(v)["a"]["path"], "/mercury/a")
        self.assertEqual(files(v)["b"]["path"], "/juno/b")
        reboot = s.Storage.load(v.dump())
        self.assertEqual(reboot.arrive(record("c"))[0], s.OK)
        self.assertEqual(files(reboot)["c"]["path"], "/mercury/c")
        self.assertEqual(reboot.events, 1)
        code = GROUP_PROJECT[:3]+[(s.META, s.DATE)]+GROUP_PROJECT[4:]
        save(reboot, 7, code, version=1)
        self.assertEqual(reboot.step((s.STATUS,)), (s.OK,7,1,1))
        self.assertEqual(reboot.step((s.ACTIVATE,7,2)), (s.OK,7,2))
        self.assertEqual({f["path"] for f in files(reboot).values()}, {"/2041/a","/2041/b","/2041/c"})
        for name, (_, checksum) in original.items():
            self.assertEqual(layout(reboot)[name][1], checksum)
        self.assertEqual(reboot.step((s.ACTIVATE,7,1)), (s.OK,7,1))
        self.assertEqual(files(reboot)["a"]["path"], "/mercury/a")

    def test_pinned_dependencies_compatible_replacement_and_stale_draft(self):
        v = self.v
        save(v, 1, [(s.ARG,), (s.META,s.PROJECT)], output=s.STR)
        save(v, 2, GROUP_OBJECT)
        save(v, 1, [(s.ARG,), (s.META,s.DATE)], output=s.STR, version=1)
        self.assertEqual(v.step((s.DEPENDENCIES,2,1)), (s.OK,1,1,1))
        self.assertEqual(v.step((s.ACTIVATE, 2, 1))[0], s.OK)
        self.assertEqual(files(v)["a"]["path"], "/mercury/a")
        draft(v, [(s.ARG,), (s.META,s.VERSION)], output=s.INT)
        self.assertEqual(v.step((s.SAVE,1,1)), (s.REVISION,))
        self.assertEqual(v.step((s.SAVE,1,2)), (s.TYPE,))
        self.assertEqual(v.step((s.DISCARD,)), (s.OK,))
        self.assertEqual(v.step((s.SAVE,1,2)), (s.HANDLE,))

    def test_atomic_conflicts_and_no_irreversible_deletion(self):
        v = s.Storage([record("same", parent="/a"), record("same", parent="/b")])
        save(v, 1, GROUP_PROJECT)
        before = v.dump()
        self.assertEqual(v.step((s.ACTIVATE,1,1)), (s.CONFLICT,))
        self.assertEqual(v.dump(), before)
        self.assertEqual(v.step((s.STATUS,)), (s.OK,0,0,0))
        v = s.Storage([record("same", parent="/a")])
        save(v, 1, GROUP_PROJECT)
        v.step((s.ACTIVATE,1,1))
        before = v.dump()
        self.assertEqual(v.arrive(record("same", parent="/b")), (s.CONFLICT,))
        self.assertEqual(v.dump(), before)
        for name in ("..", ".", "a/b", "/etc/passwd"):
            self.assertEqual(v.arrive(record(name)), (s.SYNTAX,))
        self.assertEqual(v.dump(), before)

    def test_feedback_repair_and_effect_free_probe(self):
        v = self.v
        file = files(v)["a"]["id"]
        draft(v, [(s.ARG,), (s.META,s.DATE)], output=s.VOID)
        self.assertEqual(v.step((s.PROBE,file)), (s.TYPE,))
        self.assertEqual(v.step((s.APPEND,s.DROP)), (s.OK,3))
        self.assertEqual(v.step((s.PROBE,file)), (s.OK,s.VOID,0,0))
        # Two numeric strings yield a preview-only string handle. Reading the
        # preview table cannot add that string to persistent bindings.
        draft(v, [(s.CONST_STR, 1),(s.CONST_STR,2),(s.CONCAT,)], output=s.STR)
        before=v.dump()
        self.assertEqual(v.step((s.PROBE,file))[1],s.STR)
        self.assertIn(b"-archive", bytes(v.step((s.PROBE_STRINGS,))))
        self.assertEqual(v.dump(),before)
        draft(v, [(s.ROOT,), (s.IF_FALSE_SKIP,1), (s.DROP,)])
        self.assertEqual(v.step((s.SAVE,3,0)), (s.TYPE,))

    def test_limited_capability_and_fuel(self):
        v = self.v
        v2 = v.restrict(s.READ_GRANT)
        save(v, 1, GROUP_PROJECT)
        self.assertEqual(v2.step((s.RUN,1,files(v)["a"]["id"])), (s.PERMISSION,))
        self.assertEqual(v2.step((s.ACTIVATE,1,1)), (s.PERMISSION,))
        self.assertEqual(v2.arrive(record("more")), (s.PERMISSION,))
        self.assertEqual(v2.restrict(0).step((s.CATALOG,)), (s.PERMISSION,))
        draft(v2, [(s.ARG,)], output=s.FILE)
        self.assertEqual(v2.step((s.SAVE,3,0)), (s.PERMISSION,))
        self.assertEqual(v2.step((s.PROBE,files(v)["a"]["id"]))[0], s.OK)
        before = v.dump()
        self.assertEqual(v.arrive(record("large",content=b"x"*(s.MAX_FILE_BYTES+1))), (s.QUOTA,))
        self.assertEqual(v.dump(), before)
        # Repeated compatible versions pin earlier programs; excessive call depth refuses atomically.
        save(v, 4, [(s.ARG,),(s.DROP,)])
        for old in range(1,s.MAX_DEPTH+1):
            save(v, 4, [(s.ARG,),(s.CALL,4)],version=old)
        before = v.dump()
        self.assertEqual(v.step((s.ACTIVATE,4,s.MAX_DEPTH+1)), (s.QUOTA,))
        self.assertEqual(v.dump(), before)

    def test_distinct_peer_and_rescan_on_arrivals(self):
        v = s.Storage([record("a"),record("b",version=2)], strings=["archive"])
        # Predicate = group(outer)==group(peer) and version(outer)<version(peer)
        pred = [(s.ARG,),(s.META,s.GROUP),(s.PEER,),(s.META,s.GROUP),(s.EQ,),
                (s.ARG,),(s.META,s.VERSION),(s.PEER,),(s.META,s.VERSION),(s.LT,),(s.AND,)]
        save(v, 13, pred, output=s.BOOL)
        archive = [(s.ARG,),(s.ANY,13),(s.IF_FALSE_SKIP,5),(s.ARG,),(s.ROOT,),
                   (s.CONST_STR,1),(s.CHILD_DIR,),(s.MOVE,)]
        save(v,14, archive)
        save(v,16,[(s.EACH_FILE,14)])
        self.assertEqual(v.step((s.ACTIVATE,16,1)),(s.OK,16,1))
        self.assertEqual(files(v)["a"]["path"],"/archive/a")
        v = s.Storage.load(v.dump())
        self.assertEqual(v.arrive(record("c",version=3))[0],s.OK)
        self.assertEqual({n["path"] for n in files(v).values()},{"/archive/a","/archive/b","/inbox/c"})
        self.assertEqual(v.events,1)

    def test_probe_binds_referenced_object_versions(self):
        v = self.v
        save(v, 1, [(s.ARG,), (s.META,s.PROJECT)], output=s.STR)
        draft(v, GROUP_OBJECT)
        file = files(v)["a"]["id"]
        self.assertEqual(v.step((s.PROBE, file))[0], s.OK)
        other = v.restrict(s.ALL_GRANTS)
        save(other, 1, [(s.ARG,), (s.META,s.DATE)], output=s.STR, version=1)
        self.assertEqual(v.step((s.SAVE,2,0)), (s.REVISION,))
        self.assertEqual(v.step((s.PROBE,file))[0],s.OK)
        self.assertEqual(v.step((s.SAVE,2,0)),(s.OK,2,1))

    def test_numeric_guest_uses_no_host_io(self):
        code = """
import sys
from experiments.native_modality_v4.storage import Storage
v=Storage([dict(name='a',content=b'data',project='x')])
def guard(name, args):
    if name in ('open','compile','exec','subprocess.Popen','os.system','socket.__new__'):
        raise AssertionError(name)
sys.addaudithook(guard)
for packet in ((1,),(2,),(3,1,0),(4,1),(4,3),(4,1),(4,2,2),(4,4),(4,5),
               (5,2),(6,3,0),(7,3,1)):
    assert v.step(packet)[0] == 0
assert v.arrive(dict(name='b',content=b'fresh',project='z'))[0] == 0
assert any(n['path']=='/z/b' for n in v.snapshot())
"""
        subprocess.run([sys.executable,"-S","-c",code],check=True,
                       cwd=Path(__file__).resolve().parents[3])

    def test_same_revision_cannot_be_saved_twice(self):
        v = self.v
        other = v.restrict(s.ALL_GRANTS)
        for session in (v,other):
            draft(session,GROUP_PROJECT)
        barrier=threading.Barrier(2)
        results=[]
        def attempt(session):
            barrier.wait()
            results.append(session.step((s.SAVE,2,0))[0])
        threads = [threading.Thread(target=attempt,args=(session,)) for session in (v,other)]
        for t in threads:t.start()
        for t in threads:t.join()
        self.assertCountEqual(results, [s.OK,s.REVISION])

    def test_new_file_from_bytes_and_no_content_overwrite(self):
        v = self.v
        f = files(v)["a"]["id"]
        draft(v, [(s.ROOT,), (s.CONST_STR,2), (s.ARG,), (s.CONTENT,), (s.CREATE,)], output=s.FILE)
        self.assertEqual(v.step((s.SAVE,3,0)),(s.OK,3,1))
        self.assertEqual(v.step((s.RUN,3,f))[0],s.OK)
        self.assertEqual(files(v)["archive"]["content"],files(v)["a"]["content"])
        before=v.dump()
        self.assertEqual(v.step((s.RUN,3,f)),(s.CONFLICT,))
        self.assertEqual(v.dump(),before)

    def test_binary_restart_in_fresh_process(self):
        v = self.v
        save(v, 3, GROUP_PROJECT)
        v.step((s.ACTIVATE,3,1))
        with tempfile.TemporaryDirectory() as tmp:
            image=Path(tmp)/"device.bin"
            image.write_bytes(v.dump())
            code = """
import sys
from pathlib import Path
from experiments.native_modality_v4.storage import Storage
v=Storage.load(Path(sys.argv[1]).read_bytes())
assert v.arrive(dict(name="fresh", content=b"data", project="x"))[0]==0
assert any(n["path"]=="/x/fresh" for n in v.snapshot())
assert v.events==1 and not ({"torch","transformers","subprocess"} & sys.modules.keys())
"""
            subprocess.run([sys.executable,"-S","-c",code,str(image)], check=True,
                           cwd=Path(__file__).resolve().parents[3])
        damaged = bytearray(v.dump())
        damaged[-1] ^= 1
        with self.assertRaises(s.Refusal):
            s.Storage.load(bytes(damaged))

    def test_real_v3_mount_rejects_foreign_ticket_and_stale_process(self):
        # The existing kernel imports its emulator, an optional v3 dependency.
        abi = Path(__file__).resolve().parents[2]/"native_computational_abi"
        sys.path.insert(0,str(abi))
        try:
            from kernel import Kernel
        except ModuleNotFoundError as e:
            if e.name not in ("unicorn","capstone"):
                raise
            self.skipTest("v3 emulator dependency unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            kernel=Kernel(Path(tmp)/"kernel.db")
            ticket=self.v.mount(kernel)
            stale=s.Storage.reopen(kernel,ticket)
            save(self.v,1,GROUP_PROJECT)
            self.v.step((s.ACTIVATE,1,1))
            self.assertEqual(stale.arrive(record("stale")), (s.REVISION,))
            with self.assertRaises(ValueError):
                s.Storage.reopen(kernel,ticket[:-1]+bytes([ticket[-1]^255]))
            # A failed durable update leaves both the in-memory and on-disk state untouched.
            with closing(kernel.connect()) as db, db:
                db.execute("CREATE TRIGGER reject_update BEFORE UPDATE ON wb_storage_v4 "
                           "BEGIN SELECT RAISE(FAIL,'simulated disk failure'); END")
                db.execute("CREATE TRIGGER reject_insert BEFORE INSERT ON wb_storage_v4 "
                           "BEGIN SELECT RAISE(FAIL,'simulated disk failure'); END")
            before = self.v.dump()
            self.assertEqual(self.v.arrive(record("broken")), (s.UNAVAILABLE,))
            self.assertEqual(self.v.dump(), before)
            with self.assertRaises(sqlite3.DatabaseError):
                s.Storage().mount(kernel)
            with closing(kernel.connect()) as db,db:
                self.assertEqual(db.execute("SELECT COUNT(*) FROM wb_volumes").fetchone()[0],1)
                db.execute("DROP TRIGGER reject_update")
                db.execute("DROP TRIGGER reject_insert")
            reopen=s.Storage.reopen(kernel,ticket)
            self.assertEqual(reopen.arrive(record("new"))[0],s.OK)
            self.assertEqual(files(s.Storage.reopen(kernel,ticket))["new"]["path"],"/mercury/new")


if __name__ == "__main__":
    unittest.main()
