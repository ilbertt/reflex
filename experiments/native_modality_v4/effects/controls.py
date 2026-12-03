"""CPU checks for split independence, actual executable composition, and oracle sensitivity."""
import unittest
from . import fixtures as fx
from .. import storage as vm
from ..corpus import checked


def installed_calls(session):
    reply = session.step((vm.OBJECTS,))
    i = 2
    for _ in range(reply[1]):
        slot, revision, inp, out, length, size = reply[i:i+6]
        i += 6
        body = reply[i:i+size]
        i += size
        if slot==16:
            ins = []
            j = 0
            while j<len(body):
                w = body[j]
                ins.append(body[j+1:j+w+1])
                j += w+1
            if (inp,out)!=(vm.FILE,vm.VOID) or len(ins)!=4:
                return None
            if ins[0]!=(vm.ARG,) or ins[2]!=(vm.ARG,) or ins[1][:1]!=(vm.CALL,) or ins[3][:1]!=(vm.CALL,):
                return None
            return [ins[1][1],ins[3][1]]
    return None


class EffectControls(unittest.TestCase):
    def test_splits(self):
        train,test = fx.training(),fx.evaluation()
        self.assertEqual(len(train),162)
        self.assertEqual(len(test),20)
        self.assertTrue({r.effects for r in train}.isdisjoint({r.effects for r in test}))
        self.assertTrue({r.prompt for r in train}.isdisjoint({r.prompt for r in test}))
        self.assertTrue({r.seed for r in train}.isdisjoint({r.seed for r in test}))
        self.assertEqual(len({r.seed for r in test}),10)
        self.assertEqual(set(fx.KIMI.values()) & {s for row in fx.LANG for s in row},set())

    def test_wrong_opaque_read_and_bad_composition(self):
        for trial in fx.evaluation():
            env = fx.device(trial,fx.reference_bank())
            chunks = fx.teacher(trial,True)
            checked(env,chunks[0]+chunks[1])
            expected = [fx.slots(trial)[k] for k in trial.effects]
            self.assertEqual(installed_calls(env),expected)
            self.assertTrue(fx.verify(trial,env)["success"])
            wrong = fx.device(trial,fx.reference_bank())
            renamed = [(vm.APPEND,vm.CALL,fx.slots(trial)[4]) if p[:2]==(vm.APPEND,vm.CALL) else p for p in chunks[1]]
            checked(wrong,chunks[0]+renamed)
            bad = fx.verify(trial,wrong)
            self.assertFalse(bad["success"])
            self.assertEqual(bad["events"],2)
            self.assertTrue(all(r["locations"]==r["preserved"]==r["count"] and r["names"]==0 for r in bad["states"]))
