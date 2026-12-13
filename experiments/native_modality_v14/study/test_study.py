"""Fast, offline invariants. No guest or trained weights required."""
import unittest
from .guest import jobs
from .panel import LO, HI, SEQUENCES, answer, cases, hidden, sequence
from .report import holm, interval, paired
from .verifier import assess, live_calls, observe, typed, value


class StudyTests(unittest.TestCase):
    def test_schedule(self):
        requests = cases()
        self.assertEqual(len(requests),16)
        self.assertTrue(all(not text[0].isdigit() for _,_,text in requests.values()))
        panel = list(jobs("exec"))
        self.assertEqual(len(panel),196)
        self.assertEqual(len({(r["ident"],r["seed"],r["arm"]) for r in panel}),196)
        self.assertEqual([r["arm"] for r in panel[:4]],list("ABCD"))
        self.assertEqual([r["arm"] for r in panel[10:14]],list("BCDA"))
        for key in SEQUENCES:
            stages = sequence(key)
            self.assertEqual([p[1] for p in stages],[0,1,2,2,1,3])
            self.assertTrue(stages[4][-1].startswith("/replace "))
            for _,_,goal,_ in stages:
                self.assertEqual(len(hidden(goal)[0]),276)
                self.assertIsInstance(answer(goal,2,3,7,-5),int)

    def test_signed_order(self):
        self.assertIsNone(answer("surplus",HI,1,0,0))
        self.assertIsNone(answer("units",LO,0,0,0))
        self.assertEqual(answer("redirect",53,9,0,0),9)
        self.assertEqual(answer("backup",-1,29,0,0),29)
        self.assertEqual(observe(lambda x,y,a,l:a+x,[1,0,2,4,1,-1]),[0,2])
        self.assertEqual(observe(lambda x,y,a,l:l-x,[1,0,2,4,2,-1]),[0,4])
        self.assertEqual(observe(lambda *p:answer("sum",*p),[HI,1,0,0,2,0]),[6,0])

    def test_conditional_and_pins(self):
        # A dead output can still cause overflow because all instructions execute.
        dead = ((1,0,0,0),(2,0,0,0),(6,0,1,0),(9,0,1,0),(11,3,0,1))
        typed(dead,{})
        self.assertIsNone(value(dead,{},HI,1,0,0))
        env = {2:(((3,0,0,0),(4,0,0,0),(6,0,1,0)),19)}
        graph = ((1,0,0,0),(2,0,0,0),(12,2,1,0))
        typed(graph,env)
        self.assertEqual(value(graph,env,1,2,3,4),19)
        self.assertEqual(live_calls(graph),[2])
        self.assertFalse(live_calls(graph+((1,0,0,0),)))
        with self.assertRaises(AssertionError):
            typed(graph,{})
        with self.assertRaises(AssertionError):
            typed(((1,0,0,0),(6,1,0,0)),{})

    def test_wrong_operand(self):
        correct = ((1,0,0,0),(2,0,0,0),(7,0,1,0))
        self.assertTrue(assess("sub",correct,{})["correct"])
        swapped = correct[:-1]+((7,1,0,0),)
        self.assertFalse(assess("sub",swapped,{})["correct"])

    def test_cluster_and_holm(self):
        def sample(win):
            return [dict(ident=f"{i:02d}{w}",seed=s,stages={"target":{"correct":win}})
                    for i in range(8) for w in "ab" for s in range(3)]
        result = paired(sample(True),sample(False),"target","correct")
        self.assertEqual(result["n"],48)
        self.assertEqual(result["exact_p"],2/256)
        self.assertEqual(paired(sample(True),sample(True),"target","correct")["exact_p"],1)
        tests = [dict(exact_p=x) for x in [0.09,0.01,0.012,1]]
        holm(tests)
        self.assertEqual([t["holm_p"] for t in tests],[0.18,0.04,0.04,1])
        self.assertIsNone(interval(0,0))
        self.assertAlmostEqual(interval(0,6)[1],0.390334,places=5)


if __name__ == "__main__":
    unittest.main()
