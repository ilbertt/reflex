"""Regression controls at the binary policy, clock, resource and isolation boundaries."""
import subprocess
import unittest

from experiments.native_modality_v6 import worker as w
from experiments.native_modality_v6.schedule_abi import HANDLE, OK, STALE
from .device import LifecycleDevice, NO_ACTION
from .mechanisms import Control, Timers, clock
from .probe import drive, long_job
from .runtime import Runtime, Work
from .trials import job

# Minimal graph returns true, 1, false and no timer on arrivals.
ALWAYS = [[1,0],[2,1,1],[2,1,0],[2,4,2,1],[2,4,1,2],[2,1,-1],
          [3,3,1,4,5],[4,101],[5]]

class DeviceTests(unittest.TestCase):
    def test_snapshot_revalidates_committed_revision(self):
        empty = LifecycleDevice()
        self.assertEqual(LifecycleDevice.load(empty.dump()).program, empty.program)
        first, _ = empty.transaction(ALWAYS)
        second, _ = first.transaction([[1, 1], *ALWAYS[1:]])
        self.assertEqual(second.step([1, 2]), (OK,))
        image = second.dump()
        reopened = LifecycleDevice.load(image)
        self.assertEqual(reopened.program, second.program)
        self.assertIsNone(reopened.draft)
        with self.assertRaises(ValueError):
            LifecycleDevice.load(image[:-1] + bytes([image[-1] ^ 1]))

    def test_numeric_only_and_atomic(self):
        d=LifecycleDevice()
        installed,receipts=d.transaction(ALWAYS)
        self.assertTrue(all(r[0]==OK for r in receipts))
        self.assertEqual(installed.decide((1,1,1,1,1,1,1,1,1,0,9)),(True,1,False,-1))
        self.assertEqual(installed.decide((1,1,1,1,1,1,1,1,2,0,9)),NO_ACTION)
        for bad in ([["BEGIN",1],[5]],[[1,True],[5]],[[1,1],[2,2,12],[5]],
                    [[1,1],[2,1,0],[3,1,1,1,1],[5]],[[1,0],[5]],[[1,1],[4,999],[5]]):
            self.assertIsNone(installed.transaction(bad)[0])
            self.assertEqual(installed.program.revision,1)

    def test_cancelled_and_superseded_timer(self):
        timers=Timers()
        a=timers.arm(2,1,100)
        self.assertEqual(a,timers.arm(2,1,100))
        b=timers.arm(2,1,101)
        self.assertFalse(timers.consume(2,a,1))
        self.assertFalse(timers.consume(2,b,2))
        self.assertEqual(timers.due(101),[(b,2)])
        timers.disarm(2)
        self.assertFalse(timers.consume(2,b,1))

    def test_deadline_crossing_during_decision(self):
        r=Runtime()
        try:
            self.assertTrue(r.install(ALWAYS))
            waiting=job(9,3,200)
            r.submit(waiting,clock()-25_000_000)
            r.arm_from_decision(waiting,20,19)
            due=r.timers.due(clock())
            self.assertEqual(len(due),1)
            token,jid=due[0]
            self.assertTrue(r.timers.consume(jid,token,r.generation))
            r.arm_from_decision(waiting,20,25)
            self.assertFalse(r.timers.active)
        finally:
            r.close()

    def test_wall_limit_during_stopped_large_submission(self):
        r=Runtime()
        try:
            self.assertTrue(r.install(ALWAYS))
            task=Work(3,1,1,1,((w.FNV64,128),),bytes(1<<20),b"",900,w.Limits(wall_ms=70))
            r.submit(task,clock())
            r.dispatch(1)
            self.assertEqual(r.control((Control.SLEEP,3)),(OK,))
            self.assertTrue(drive(r,lambda:task.state=="failed"))
            receipt=next(t for t in r.trace if t["action"]=="receipt")
            self.assertEqual(receipt["reason"],w.WALL)
        finally:
            r.close()

    def test_real_sleep_resume_control(self):
        r=Runtime()
        try:
            self.assertTrue(r.install(ALWAYS))
            self.assertEqual(r.control((Control.POLICY,1)),(OK,1,1))
            self.assertEqual(r.control((Control.INSPECT,900)),(HANDLE,))
            item=long_job(2)
            r.submit(item,clock())
            r.dispatch(1)
            self.assertEqual(r.control((Control.SLEEP,2)),(OK,))
            slot=r.slots[r.running[2]]
            state=subprocess.check_output(["ps","-o","state=","-p",str(slot.child.pid)],text=True).strip()
            self.assertIn("T",state)
            self.assertEqual(r.control((Control.SLEEP,2)),(STALE,))
            self.assertEqual(r.control((Control.WAKE,2)),(OK,))
            self.assertTrue(drive(r,lambda:item.state=="done"))
            self.assertEqual(item.output,item.expected)
        finally:
            r.close()

if __name__=="__main__":
    unittest.main()
