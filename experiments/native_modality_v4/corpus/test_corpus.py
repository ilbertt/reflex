import unittest
from . import audit_state, build, cases, checked, demo_pair, layout, library_handles, memory_lessons, teacher, verify
from .audit import correction


class StorageCorpusTests(unittest.TestCase):
    def test_composition_and_unseen_duplicate_reference(self):
        for case in (next(c for c in cases("test") if c.law == law)
                     for law in ("nested_project_date","group_rename","duplicates","versions")):
            for memory in (False,True):
                s = build(case,memory)
                checked(s,teacher(case,memory))
                self.assertTrue(verify(case,s)["success"])

    def test_persistence_requires_actual_handler(self):
        case = cases("test")[0]
        self.assertFalse(verify(case,build(case))["success"])
        session = build(case)
        checked(session, teacher(case)[:-1])
        self.assertEqual(verify(case,session)["events"], 0)

    def test_preference_and_future(self):
        first, second = demo_pair()
        s = build(first)
        checked(s,teacher(first))
        initial_ids = {f["original"]:f["id"] for f in s.snapshot() if f["kind"]=="file"}
        for n, incoming in enumerate(layout(first)[1][:2], 1):
            self.assertEqual(s.arrive(incoming)[0],0)
            self.assertTrue(audit_state(first,s,n)["success"])
        checked(s,teacher(second))
        out = verify(second,s,previous=first,previous_arrivals=2)
        self.assertTrue(out["success"])
        self.assertTrue(all(initial_ids.get(f["original"],f["id"]) == f["id"]
                            for f in s.snapshot() if f["kind"] == "file"))

    def test_scope_and_missing_helper(self):
        bank = {i:r[2] for i,r in enumerate(memory_lessons(),1)}
        found = set()
        for case in cases("test")[:12]:
            found.add(tuple(library_handles(case).values()))
            s = build(case,True,bank)
            checked(s,teacher(case,True))
            self.assertTrue(verify(case,s)["success"])
        self.assertGreater(len(found),1)
        case = cases("test")[0]
        missing = build(case,True,{})
        with self.assertRaises(ValueError):
            checked(missing,teacher(case,True))

    def test_stale_recovery(self):
        case = next(c for c in cases("test") if c.previous)
        self.assertEqual(correction(case)["reply"],(4,))
