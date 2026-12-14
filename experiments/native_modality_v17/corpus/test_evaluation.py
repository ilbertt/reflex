"""Independent Boat tests for the scorer. Uses the real public R16 runtime."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from experiments.native_modality_v16.study.oracle import machine
from experiments.native_modality_v16.native.evaluate import build
from .. import evaluate as ev


# r1 length, r2 one, r3 index, r4 sum, r5 predicate, r6 item.
SUM=[[2,1,0,0],[5,2,1,0],[9,5,3,1],[15,5,8,0],[18,6,0,3],
     [6,4,4,6],[6,3,3,2],[14,2,0,0],[13,4,0,0]]
ZERO=[[13,4,0,0]]
LENGTH=[[2,1,0,0],[13,1,0,0]]
STOP=[0,0,0,0]


def record(rows=SUM, fn=sum):
    # Three probes are intentionally ambiguous. The empty and nonempty hidden
    # streams collectively discriminate zero, length and genuine summation.
    return dict(id="toy",family="toy",split="test",prompt="sum the readings",rows=rows,
                cases=[[xs,i+13,fn(xs),i+13] for i,xs in enumerate(
                    [[-6,6],[0],[3,0,-3],[3,7,-4],[],[-8],list(range(64))])])


def tape(rows):
    return copy.deepcopy(rows+[STOP])


class Evaluation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        lib=Path(cls.tmp.name)/"test.so"
        cls.lib=build(lib)
        cls.execute=staticmethod(machine(lib))

    def setUp(self):
        self.j=ev.Judge(self.lib,self.execute,record())

    def test_illegal_rows_and_dynamic_faults(self):
        for bad in ([], [None], [[13]], [[5,1,1<<31,0]], [[13,True,0,0]],
                    [[0,0,0,0]], [[13,16,0,0]], [[13,1,0,7]],
                    [[12,2,1,0]], [[15,1,-1,0]], ZERO*97):
            self.assertEqual(self.j.check(bad,0),"invalid",bad)
        self.assertEqual(self.j.check([[14,0,0,0]],0),"trap_5")
        self.assertEqual(self.j.check([[13,0,0,0]],0),"trap_3")
        self.assertEqual(self.j.check([[18,1,0,2],[13,1,0,0]],4),"trap_4")

    def test_hidden_state_and_input_identity(self):
        self.assertEqual(self.j.check(ZERO,0),"ok")
        self.assertEqual(self.j.check([[4,4,0,0]]+ZERO,0),"wrong")
        self.assertEqual(self.j.check([[19,0,2,4]]+ZERO,0),"wrong")
        self.assertEqual(self.j.hidden(SUM)["status"],"ok")
        self.assertEqual(self.j.r["cases"][0][0],[-6,6])

    def test_visible_guard_cannot_read_hidden(self):
        j=self.j
        with self.assertRaises(ValueError):
            ev.Judge(self.lib,self.execute,dict(record(),cases=j.r['cases'][:3]))
        first=j.guard([ZERO,SUM])
        self.assertEqual(first,dict(index=0,checks=6,answers=3))
        self.assertEqual({i for _,i in j.cache},{0,1,2})
        self.assertEqual(j.hidden(ZERO)["status"],"wrong")
        second=ev.evaluate(self.lib,self.execute,j.r,dict(free=[ZERO,SUM],stopped=[True,True]),None)
        self.assertEqual(second['coverage'],1)
        self.assertEqual(second['choices']['feedback']['status'],'wrong')
        self.assertEqual(second['choices']['feedback']['index'],0)
        self.assertEqual(second['choices']['feedback']['first_miss'],3)
        self.assertEqual(ev.summarize([second])['feedback']['wrong'],1)

    def test_eos_and_feedback(self):
        p=dict(free=[SUM,LENGTH,SUM],stopped=[False,True,True])
        r=ev.evaluate(self.lib,self.execute,self.j.r,p,None)
        self.assertEqual(r['first']['status'],'absent')
        self.assertEqual((r['exact'],r['valid'],r['stopped']),(False,False,False))
        self.assertEqual(r['choices']['guarded']['answers'],0)
        self.assertEqual(r['choices']['feedback']['index'],2)
        self.assertEqual(r['choices']['feedback']['status'],'ok')
        self.assertEqual(r['coverage'],1)
        self.assertEqual(ev.summarize([r])['feedback']['rescued'],1)

    def test_masked_memory_intervention(self):
        self.assertEqual(ev.blocks(SUM),[(0,2),(2,4),(4,8),(8,9)])
        bad=tape(SUM)
        bad[4][2]=2       # LOAD source is scalar 1 rather than input handle.
        teacher=copy.deepcopy(bad)
        teacher[-1]=[13,1,0,0]
        pred=dict(teacher=teacher,teacher_op=bad,privileged=tape(SUM))
        initial=copy.deepcopy(pred)
        report=ev.intervention(self.j,pred)
        self.assertEqual(pred,initial)
        c,d=report['counts'],report['diagnostic']
        self.assertEqual((c['memory_n'],c['memory_hit']),(2,1))
        self.assertEqual((c['op'],c['exact'],c['eos']),(9,8,0))
        self.assertEqual((c['blocks'],c['block_exact'],c['block_substitutions']),(4,3,3))
        self.assertEqual(d['gold_op'],'trap_3')
        self.assertEqual(d['gold_op_memory'],'ok')
        self.assertEqual(d['gold_op_targets'],'trap_3')
        self.assertEqual(d['source_prefix_length'],'ok')

    def test_flow_and_call_interventions(self):
        # The function returns the square of the array length.
        gold=[[2,1,0,0],[12,2,3,1],[13,2,0,0],[8,1,0,0],[13,1,0,0]]
        j=ev.Judge(self.lib,self.execute,record(gold,lambda xs:len(xs)**2))
        bad=tape(gold)
        bad[1][2]=4      # skips multiplication, returns the zeroed r1
        data=ev.intervention(j,dict(teacher=bad,teacher_op=bad))
        c,d=data['counts'],data['diagnostic']
        self.assertEqual((c['function_n'],c['function_hit']),(1,0))
        self.assertEqual(d['gold_op'],'wrong')
        for k in ('gold_op_targets','gold_flow','gold_structure'):
            self.assertEqual(d[k],'ok')
        early=tape(SUM)
        early[3][2]=10   # invalid forward branch
        report=ev.intervention(self.j,dict(teacher=early,teacher_op=early))
        self.assertEqual(report['diagnostic']['gold_op'],'invalid')
        self.assertEqual(report['diagnostic']['gold_op_targets'],'ok')
        self.assertEqual(report['counts']['branch_hit'],1)

    def test_local_prefix_is_not_free_generation(self):
        pred=dict(free=[LENGTH],stopped=[True],teacher=tape(SUM),teacher_op=tape(SUM))
        r=ev.evaluate(self.lib,self.execute,self.j.r,pred,[SUM])
        self.assertEqual(r['counts']['exact'],len(SUM))
        self.assertEqual(r['first']['status'],'wrong')
        self.assertEqual(r['choices']['feedback']['status'],'abstain')
        self.assertEqual(r['choices']['memory']['status'],'ok')
        self.assertEqual(r['choices']['memory']['index'],1)

    def test_restricted_text(self):
        j=ev.Judge(self.lib,self.execute,self.j.r,text=True)
        for program in ("def f(xs,state):\n    import os\n    return 0,state",
                        "def f(xs,state):\n    return len(xs)*0,open('never')",
                        "def f(xs,state):\n    while 1:\n        state = 0\n    return 0,state"):
            self.assertEqual(j.check(program,0),'text_Reject')
        self.assertEqual(j.hidden("def f(xs,state):\n    return sum(xs), state")['status'],'ok')
        self.assertEqual(j.hidden("def f(xs,state):\n    return sum(xs), 0")['status'],'wrong')

    def test_retrieval_per_item(self):
        # Full public scoring entry point. The memory pool must be the list
        # for this request, not the table keyed by all evaluation IDs.
        with tempfile.TemporaryDirectory() as work:
            root=Path(work)
            data=[]
            for i in range(4):
                rows=[[5,1,i,0],[13,1,0,0]]
                rec=record(rows,lambda xs:i)
                rec.update(id='train'+str(i),prompt='value '+str(i),split='train')
                data.append(rec)
            entries=[]
            for i,split in enumerate(('test','dev','wording')):
                rec=dict(data[i],id=split,split=split)
                data.append(rec)
                entries.append(dict(id=split,free=[LENGTH],stopped=[True]))
            path=root/'models'/'new'
            path.mkdir(parents=True)
            (path/'predictions.json').write_text(json.dumps(entries))
            (root/'pairs.json').write_text(json.dumps(data))
            ev.run(root/'pairs.json',path.parent,root/'out')
            result=json.loads((root/'out'/'scores.json').read_text())
            for split in ('test','dev','wording'):
                self.assertEqual(result['new'][split]['memory']['correct'],1)
                self.assertEqual(result['new'][split]['feedback']['correct'],0)


if __name__=="__main__":
    unittest.main()
