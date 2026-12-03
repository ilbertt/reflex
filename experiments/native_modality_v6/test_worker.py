import os
import unittest
from . import worker as w


class WorkerTests(unittest.TestCase):
    def test_numeric_programs_and_signed_receipts(self):
        with w.WorkerSupervisor() as supervisor:
            a=supervisor.wait(supervisor.start([(w.SAMPLE,5,3,2)],bytes(range(15))))
            self.assertEqual(a.output,bytes([0,2,4,10,12,14]))
            self.assertEqual((a.state,a.reason,a.filter_enabled),(w.SUCCEEDED,w.OK,True))
            self.assertGreater(a.child_uid,0)
            for program in ("run",[(w.XOR,"key")],[(w.XOR,True)],[[99]],[],[(w.AFFINE,3)]):
                with self.assertRaises((ValueError,TypeError)):
                    supervisor.start(program,b"abc")
            with self.assertRaises(ValueError):
                supervisor.start([(w.XOR,0)],b"z"*(w.MAX_BYTES+1))
            self.assertGreater(a.wall_ns,0)
            supervisor.forget(next(iter(supervisor._jobs)))
            self.assertEqual(len(supervisor._jobs),0)

    def test_scoped_handles_isolation_and_atomic_failure(self):
        with w.WorkerSupervisor() as a, w.WorkerSupervisor() as b:
            h=a.start([(w.FNV64,224)],bytes(w.MAX_BYTES))
            with self.assertRaises(KeyError):b.cancel(h)
            with self.assertRaises(KeyError):a.cancel(os.getpid())
            with self.assertRaises(KeyError):a.pause(None)
            with self.assertRaises(RuntimeError):a.start([(w.XOR,1)],b"x")
            a.pause(h)
            self.assertEqual(a.poll(h).state,w.PAUSED)
            self.assertEqual(a.cancel(h).state,w.CANCELLED)
            bad=a.wait(a.start([(w.XOR,1),(w.SAMPLE,4,4,1)],b"abc"))
            self.assertEqual((bad.state,bad.reason,bad.output),(w.FAILED,w.INVALID,b""))
            passed=a.wait(a.start([(w.AFFINE,2,1)],b"ABC"))
            self.assertEqual(passed.output,bytes([131,133,135]))

    def test_ownership_cleanup_and_terminal_retry(self):
        a=w.WorkerSupervisor()
        with a:
            h=a.start([(w.FNV64,224)],bytes(w.MAX_BYTES))
            a.pause(h)
        self.assertEqual(a.poll(h).state,w.CANCELLED)
        a.close()
        self.assertEqual(a.cancel(h),a.wait(h))
        with self.assertRaises(RuntimeError):a.start([(w.XOR,1)],b"after close")
