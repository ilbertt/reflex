"""Boat-only differential, persistence, numerical selection and interruption tests."""
import os
from pathlib import Path
import socket
import subprocess
import threading
import time
import unittest
from unittest.mock import patch

from . import wire
from .controller import literals,Clarify
from .oracle import cases
from .service import Remote,Server
from .session import Session


class Core:
    def __init__(self):
        self.p=subprocess.Popen([os.environ['LIVE_TEST']],stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,text=True)
    def request(self,row):
        wire.pack(row)
        print(len(row),*row,file=self.p.stdin,flush=True)
        return wire.unpack(list(map(int,self.p.stdout.readline().split())))
    def control(self,n):
        print(n,file=self.p.stdin,flush=True)
        return wire.unpack(list(map(int,self.p.stdout.readline().split())))
    def state(self):
        return self.request([0,0,0])
    def restart(self):
        return self.control(-2)
    def close(self):
        self.p.stdin.close()
        self.p.stdout.close()
        if self.p.wait(timeout=5)!=0:
            raise RuntimeError('core fixture failed')


def propose(m,actions,commit=True):
    rev=m.state()['revision']
    def cmd(op,*args):
        return m.request([op,rev,30,*args])
    s=cmd(1)
    try:
        for i,row in enumerate(actions):
            s=cmd(i*256+row[0],*row[1:])
        if commit:
            return cmd(2)
        return s
    except Exception:
        cmd(3)
        raise


def col(k,name,kind=1):
    return [11,k,kind,*wire.ascii_words(name,16)]


def formula(mode,*ops):
    return [[12,mode,0]]+[[13,*o] for o in ops]+[[13,22,0]]


class Tests(unittest.TestCase):
    def setUp(self):
        self.m=Core()
        self.addCleanup(self.m.close)

    def test_packets(self):
        a,b=socket.socketpair()
        with a,b:
            frame=wire.pack([1,4,22,wire.MIN,wire.MAX])
            a.sendall(frame[:5]);a.sendall(frame[5:])
            self.assertEqual(wire.response(b),[1,4,22,wire.MIN,wire.MAX])
        for v in (wire.MAX+1,wire.MIN-1,True,'4'):
            with self.assertRaises(ValueError):
                wire.pack([v])

    def test_rejection(self):
        m=self.m
        before=m.state()
        m.request([1,0,11])
        m.request([11,0,11,*col(999,'v')[1:]])
        for packet in ([11,0,11,*col(211,'x')[1:]],[2,1,11],[3,0,30],[2+256,0,11]):
            with self.assertRaises(wire.Refused):
                m.request(packet)
        self.assertEqual(m.request([3,0,11]),before)
        with self.assertRaises(wire.Refused):
            propose(m,[[12,1,0],[13,1,999]])
        self.assertEqual(m.state(),before)
        m.control(-3)
        with self.assertRaises(wire.Refused):
            propose(m,[col(202,'v')])
        self.assertEqual(m.state(),before)

    def test_typed_timer_and_undo(self):
        m=self.m
        s=propose(m,[col(712,'q'),col(743,'w',2),col(202,'z',3)])
        s=m.request([6,1,0,*wire.row_words(s,[-47,'test','2026-03-01'])])
        self.assertEqual(s['rows'],[[-47,'test','2026-03-01']])
        s=propose(m,formula(1,(3,0),(1,712),(7,0))+[[15,2,1]])
        m.request([6,3,0,*wire.row_words(s,[4,'next','2026-02-01'])])
        self.assertEqual(m.control(-1)['result'],-43)
        self.assertEqual(m.restart()['result'],-43)
        s=propose(m,[[14,1,2]])
        self.assertEqual(s['size'],2)
        self.assertEqual(m.request([4,s['revision'],0])['size'],1)

    def test_append_atomic(self):
        m=self.m
        s=propose(m,[col(230,'x')]+formula(1,(1,230),(3,0),(7,0))+[[15,1,1]])
        before=m.request([6,s['revision'],0,wire.MAX])
        with self.assertRaises(wire.Refused):
            m.request([6,before['revision'],0,1])
        self.assertEqual(m.restart(),before)

    def test_handles(self):
        for k in (127,2401):
            m=Core()
            try:
                s=propose(m,[col(917,'other'),col(k,'v')]+formula(0,(2,173),(1,k),(8,0))+[[15,1,1]])
                m.request([5,s['revision'],0,k])
                got=m.request([6,s['revision'],0,300,-17])
                self.assertEqual((got['result'],got['selected']),(190,[k]))
                self.assertEqual(wire.describe(got)[7]['dependencies'],[k])
            finally:
                m.close()

    def test_literals(self):
        self.assertEqual([x for x,_ in literals('2,000 +173 -17 -17 173')],[2000,173,-17,-17,173])
        for t in ('3.14','99999999999'):
            with self.assertRaises(Clarify):
                literals(t)

    def test_grok_cases(self):
        for case in cases():
            m=Core()
            try:
                try:
                    m.request([8,0,0,case['month']])
                    if case['types']:
                        # Dates here are numerical payload fixtures, no invalid calendar input allowed.
                        s=propose(m,[col(100+j,'v'+str(j),2 if t==2 else 1 if t in (1,3) else t)
                                     for j,t in enumerate(case['types'])])
                    for values in case['rows']:
                        s=m.request([6,s['revision'],0,*wire.row_words(s,values)])
                    rows=[[12,case['mode'],case['seed']]]
                    rows.extend([13,op,k+100 if op==1 else k] for op,k in case['tape'])
                    if not case['tape']:
                        got=None
                    else:
                        got=propose(m,rows)['result']
                except (ValueError,wire.Refused):
                    got=None
                self.assertEqual(got,case['expected'],case)
            finally:
                m.close()

    def test_cancel(self):
        entered=threading.Event()
        class Delayed:
            def cancel(self): pass
            def connect(self): pass
            def choose(self,messages,choices,cancel):
                entered.set()
                cancel.wait(2)
                return dict(index=0)
        s=Session(self.m,Delayed())
        s.act(dict(op='connect',revision=0))
        s.act(dict(op='ask',text='new',revision=0))
        self.assertTrue(entered.wait(2))
        s.act(dict(op='cancel',tx=s.view['tx']))
        s.worker.join(3)
        self.assertEqual(self.m.state()['revision'],0)
        self.assertFalse(s.view['preview'])

    @patch.dict(os.environ,REFLEX_LIVE_KEY='a'*32)
    def test_scores(self):
        class Fixture:
            def choose(self,messages,choices,event):
                return dict(index=1,ids=[11,12],scores=[-2.,1.],prefill=21,reused=0,ms=1.)
        with Server(Fixture(),0) as server:
            thread=threading.Thread(target=server.serve_forever,daemon=True)
            thread.start()
            peer=Remote(server.server_address[1])
            try:
                for i in range(3):
                    self.assertEqual(peer.choose([dict(role='user',content='pick')],['x','y'],threading.Event())['index'],1)
            finally:
                peer.cancel()
                server.shutdown()
                thread.join(3)
