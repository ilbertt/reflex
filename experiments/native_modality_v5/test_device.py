"""Numerical device tests with explicit, independently computed resource/file outcomes."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from . import device as d


def send(w,*packets):
    for p in packets:
        r=w.step(p)
        if r[0]:raise AssertionError((p,r))
    return r


def block(w,slot,inp,out,body,rev=0):
    return send(w,(d.BEGIN,inp,out),*((d.ADD,*x) for x in body),(d.SAVE,slot,rev))


def ev(kind,t,file=0,job=0,load=-1,memory=-1,value=0):
    return (kind,t,file,job,load,memory,value)


def fixture(image=True):
    return dict(dirs=[1,2,9],files=[dict(id=11,parent=9,name="opaque",kind=7,group=18,version=2,
                            data=b"abcdef" if image else b"raw",width=3 if image else 0,height=2 if image else 0)],
                memory=12)


def thumbnail(w,stride=2,rev=0):
    block(w,1,d.FILE,d.VOID,[(d.READ,0),(d.CONST,stride),(d.SAMPLE,1,2),(d.WRITE,0,3,7)],rev)
    if rev:return
    block(w,2,d.EVENT,d.VOID,[(d.EVENT_FIELD,3),(d.CONST,2),(d.ENQUEUE,1,1,2)])
    block(w,3,d.JOB,d.VOID,[(d.TRUE,),(d.START_IF,1,0)])
    block(w,4,d.EVENT,d.VOID,[(d.TRUE,),(d.EACH_JOB,1,3)])
    send(w,(d.REGISTER,d.E.ARRIVAL,2,1),(d.REGISTER,d.E.RESOURCE,4,1))


class DeviceTests(unittest.TestCase):
    def test_device_contract_and_pinned_queued_job(self):
        w=d.World(fixture());thumbnail(w)
        self.assertEqual(w.deliver(ev(d.E.ARRIVAL,1,file=11))[:4],(0,1,2,1))
        self.assertEqual(w.snapshot()["jobs"][0]["work_revision"],1)
        thumbnail(w,stride=1,rev=1)
        self.assertEqual(w.deliver(ev(d.E.RESOURCE,2,load=95,memory=0))[4:6],(0,0))
        w=d.World.load(w.dump())
        self.assertEqual(w.deliver(ev(d.E.RESOURCE,3,load=3,memory=2))[4:6],(10,1))
        f,g=w.snapshot()["files"]
        self.assertEqual((g["name"],g["data"],g["parent"],g["width"],g["height"]),("opaque.7",b"ac",9,2,1))
        self.assertEqual((f["data"],f["width"],f["height"]),(b"abcdef",3,2))
        self.assertEqual(w.snapshot()["jobs"][0]["finished"],3)
        # Replacing a dependency does not silently rewrite the registered handler.
        w.deliver(ev(d.E.ARRIVAL,4,file=11))
        self.assertEqual(w.snapshot()["jobs"][1]["work_revision"],1)
        self.assertEqual(w.dump(),d.World.load(w.dump()).dump())

    def test_graph_catalog_static_and_dynamic_information(self):
        w=d.World(fixture());thumbnail(w)
        rows=w.catalog()
        self.assertEqual(rows[1][:4],(2,1,d.EVENT,d.VOID))
        self.assertEqual(rows[1][11:14],(1,1,1))
        self.assertEqual(rows[1][4] & (d.QUEUE|d.DATA),d.QUEUE|d.DATA)
        self.assertEqual(rows[1][6] & (d.FILES|d.JOBS),d.FILES|d.JOBS)
        self.assertEqual(rows[1][7] & d.NEEDS_IMAGE,d.NEEDS_IMAGE)
        self.assertEqual(rows[1][8:11],(1,-1,0))
        w.deliver(ev(1,1,file=11))
        self.assertEqual(w.catalog()[1][8:11],(1,0,1))
        self.assertTrue(all(type(x) is int for x in w.step((d.DISCOVER,))))
        send(w,(d.BEGIN,d.FILE,d.INT),(d.ADD,d.CONST,2),(d.ADD,d.LT,1,9))
        self.assertEqual(w.step((d.SAVE,9,0)),(d.TYPE,))
        send(w,(d.ABORT,))
        send(w,(d.BEGIN,d.FILE,d.VOID),(d.ADD,d.CALL,1,0))
        self.assertEqual(w.step((d.SAVE,1,0)),(d.STALE,))

    def test_type_check_shadow_probe_and_nonnumeric_rejection(self):
        w=d.World(fixture())
        send(w,(d.BEGIN,d.FILE,d.VOID),(d.ADD,d.TRUE),(d.ADD,d.CONST,2),(d.ADD,d.MOVE_IF,1,0,2))
        before=w.dump()
        self.assertEqual(w.step((d.PROBE,11)),(0,0,0))
        self.assertEqual(w.dump(),before)
        self.assertEqual(w.step((d.PROBE,111)),(d.HANDLE,))
        self.assertEqual(w.step((d.ADD,"start")),(d.BAD,))
        self.assertEqual(w.step(b'{"op":3}'),(d.BAD,))
        self.assertEqual(w.deliver("event"),(d.BAD,))
        class Strange(int):pass
        self.assertEqual(w.step((Strange(1),)),(d.BAD,))
        self.assertEqual(w.dump(),before)
        send(w,(d.ABORT,),(d.BEGIN,d.FILE,d.VOID),(d.ADD,d.CONST,1),(d.ADD,d.START_IF,1,0))
        self.assertEqual(w.step((d.SAVE,8,0)),(d.TYPE,))

    def test_terminal_failure_rolls_back_work_and_resource_accounting(self):
        w=d.World(fixture(image=False));thumbnail(w)
        w.deliver(ev(d.E.ARRIVAL,1,file=11))
        before=w.dump()
        self.assertEqual(w.deliver(ev(d.E.RESOURCE,2,load=40,memory=2)),(d.TYPE,))
        self.assertEqual(before,w.dump())
        self.assertEqual(w.snapshot()["jobs"][0]["state"],0)
        w.modify_file(11,b"123456",3,2)
        self.assertEqual(w.deliver(ev(d.E.RESOURCE,2,load=40,memory=2))[4:6],(10,1))
        self.assertEqual(w.snapshot()["files"][1]["data"],b"13")

    def test_condition_controls_order_and_budget(self):
        w=d.World(dict(jobs=[dict(id=i,priority=p,cost=30,memory=4) for i,p in [(4,0),(7,2),(9,2)]]))
        block(w,1,d.JOB,d.VOID,[(d.CONST,1),(d.JOB_FIELD,0,2),(d.LT,1,2),(d.START_IF,3,0)])
        block(w,2,d.JOB,d.VOID,[(d.TRUE,),(d.START_IF,1,0)])
        block(w,3,d.EVENT,d.VOID,[(d.TRUE,),(d.EACH_JOB,1,1),(d.EACH_JOB,1,2)])
        send(w,(d.REGISTER,d.E.TIMER,3,1))
        self.assertEqual(w.deliver(ev(3,10,load=50,memory=8))[4:6],(30,4))
        self.assertEqual([j["state"] for j in w.snapshot()["jobs"]],[0,1,0])
        before=w.snapshot()["jobs"]
        block(w,3,d.EVENT,d.VOID,[(d.TRUE,),(d.EACH_JOB,1,2)],1)
        send(w,(d.REGISTER,d.E.TIMER,3,2))
        self.assertEqual(w.snapshot()["jobs"],before)
        w.deliver(ev(3,11,load=0,memory=4))
        self.assertEqual([j["state"] for j in w.snapshot()["jobs"]],[1,1,0])
        send(w,(d.UNREGISTER,d.E.TIMER))
        self.assertEqual(w.deliver(ev(3,12))[2:4],(0,0))
        self.assertEqual(w.snapshot()["jobs"][2]["state"],0)

    def test_completion_callbacks_share_outer_event_budget(self):
        w=d.World(fixture())
        w.add_job(dict(id=2,file=11,cost=30,memory=2))
        block(w,1,d.EVENT,d.VOID,[(d.TRUE,),(d.EVENT_FIELD,4),(d.START_IF,1,2)])
        block(w,2,d.EVENT,d.VOID,[(d.TRUE,),(d.CONST,2),(d.EVENT_FIELD,3),(d.MOVE_IF,1,3,2)])
        send(w,(d.REGISTER,d.E.INPUT,1,1),(d.REGISTER,d.E.COMPLETE,2,1))
        out=w.deliver(ev(d.E.INPUT,1,job=2))
        self.assertEqual(out[4:6],(30,2))
        self.assertEqual(w.snapshot()["files"][0]["parent"],2)
        self.assertEqual(w.snapshot()["completions"],1)
        self.assertEqual(w.snapshot()["events"],1)
        self.assertEqual(w.dump(),d.World.load(w.dump()).dump())

    def test_delayed_canceled_and_reprioritized_pending_jobs(self):
        w=d.World(dict(jobs=[dict(id=4,cost=5)]))
        block(w,1,d.EVENT,d.VOID,[(d.EVENT_FIELD,4),(d.EVENT_FIELD,5),(d.TRUE,),
                                  (d.PRIORITY_IF,3,1,2),(d.DEFER_IF,3,1,2)])
        block(w,2,d.EVENT,d.VOID,[(d.EVENT_FIELD,4),(d.TRUE,),(d.START_IF,2,1)])
        block(w,3,d.EVENT,d.VOID,[(d.EVENT_FIELD,4),(d.TRUE,),(d.CANCEL_IF,2,1)])
        send(w,(d.REGISTER,d.E.INPUT,1,1),(d.REGISTER,d.E.DEVICE,2,1),(d.REGISTER,d.E.TIMER,3,1))
        w.deliver(ev(d.E.INPUT,2,job=4,value=8))
        j=w.snapshot()["jobs"][0]
        self.assertEqual((j["priority"],j["ready"],j["state"]),(8,8,0))
        w.deliver(ev(d.E.DEVICE,3,job=4));self.assertEqual(w.snapshot()["jobs"][0]["state"],0)
        w.deliver(ev(d.E.TIMER,5,job=4));self.assertEqual(w.snapshot()["jobs"][0]["state"],2)
        w.deliver(ev(d.E.DEVICE,9,job=4));self.assertEqual(w.snapshot()["jobs"][0]["state"],2)

    def test_registration_transaction_and_concurrent_edit(self):
        w=d.World(fixture())
        block(w,1,d.EVENT,d.VOID,[])
        send(w,(d.REGISTER,1,1,1))
        snap=w.dump()
        send(w,(d.A.TX_BEGIN,),(d.UNREGISTER,1),(d.BEGIN,d.EVENT,d.INT),(d.ADD,d.TRUE))
        self.assertEqual(w.step((d.SAVE,2,0)),(d.TYPE,))
        self.assertEqual(w.step((d.A.TX_COMMIT,)),(d.CONFLICT,))
        self.assertEqual(w.dump(),snap)
        send(w,(d.A.TX_ABORT,))
        self.assertEqual(w.dump(),snap)
        send(w,(d.BEGIN,d.EVENT,d.VOID))
        with ThreadPoolExecutor(1) as pool:
            self.assertEqual(pool.submit(w.step,(d.BEGIN,d.FILE,d.VOID)).result(),(d.CONFLICT,))
        send(w,(d.SAVE,2,0))
        self.assertEqual(w.catalog()[1][2],d.EVENT)

    def test_grants_persist_and_no_host_execution(self):
        w=d.World(fixture());thumbnail(w)
        w.deliver(ev(d.E.ARRIVAL,1,file=11))
        limited=d.World.load(w.dump(),grants=d.OBSERVE|d.EXECUTE)
        before=limited.dump()
        with patch("builtins.open",side_effect=AssertionError), patch("os.system",side_effect=AssertionError), \
             patch("subprocess.Popen",side_effect=AssertionError),patch("builtins.eval",side_effect=AssertionError):
            self.assertEqual(limited.deliver(ev(d.E.RESOURCE,2)),(d.DENIED,))
            self.assertEqual(limited.step((d.BEGIN,d.EVENT,d.VOID)),(d.DENIED,))
            self.assertEqual(w.deliver(ev(d.E.RESOURCE,2))[0],d.OK)
        self.assertEqual(limited.dump(),before)
        with self.assertRaises(d.Refusal):d.World.load(before[:-1]+bytes([before[-1]^1]))

    def test_quota_forward_refs_and_handle_boundary(self):
        w=d.World(fixture());send(w,(d.BEGIN,d.INT,d.INT))
        for _ in range(d.MAX_NODES):send(w,(d.ADD,d.CONST,1))
        self.assertEqual(w.step((d.ADD,d.CONST,1)),(d.QUOTA,))
        send(w,(d.SAVE,1,0))
        self.assertEqual(w.step((d.REGISTER,8,1,1)),(d.BAD,))
        self.assertEqual(w.deliver(ev(1,0,file=999)),(d.HANDLE,))
        f=fixture()["files"][0]
        with self.assertRaises(d.Refusal):w.add_file(dict(f,id=12,name="../other"))
        # Non-causal event clocks and inconsistent image geometry cannot change committed state.
        w.deliver(ev(7,3))
        before=w.dump()
        self.assertEqual(w.deliver(ev(7,2)),(d.STALE,))
        with self.assertRaises(d.Refusal):w.modify_file(11,b"x",9,9)
        self.assertEqual(w.dump(),before)

    def test_atomic_synthetic_new_file_and_name_collision(self):
        w=d.World(fixture());thumbnail(w)
        before=w.dump()
        bad=dict(name="new",data=b"q",height=1,width=1)
        self.assertEqual(w.arrive(bad,ev(1,1,file=55)),(d.HANDLE,))
        self.assertEqual(w.dump(),before)
        self.assertEqual(w.arrive(bad,ev(1,1))[0],0)
        w.add_file(dict(name="new.7",data=b"unrelated",width=3,height=3))
        before=w.dump()
        self.assertEqual(w.deliver(ev(6,2)),(d.CONFLICT,))
        self.assertEqual(w.dump(),before)

    def test_durable_cross_session_compare_and_swap(self):
        from experiments.native_modality_v4.controller_demo import kernel_at
        with tempfile.TemporaryDirectory() as work:
            kernel=kernel_at(Path(work)/"data.sqlite")
            a=d.World(fixture());thumbnail(a);ticket=a.mount(kernel)
            b=d.World.reopen(kernel,ticket)
            self.assertEqual(a.dump(),b.dump())
            self.assertEqual(a.deliver(ev(1,1,file=11))[0],0)
            self.assertEqual(b.deliver(ev(1,1,file=11)),(d.STALE,))
            c=d.World.reopen(kernel,ticket)
            self.assertEqual(c.snapshot()["jobs"],a.snapshot()["jobs"])
            self.assertEqual(c.deliver(ev(6,2))[0],0)
            self.assertEqual(d.World.reopen(kernel,ticket).snapshot()["files"][1]["data"],b"ac")

if __name__=="__main__":
    unittest.main()
