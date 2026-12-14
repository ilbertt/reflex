"""Disconnected human-input trials. No plans or machine actions sent by this driver.
The test operator answers guest questions. Assertions below are outside the guest."""
import argparse
import os
from contextlib import contextmanager
import gzip
import json
from pathlib import Path
import shutil
import tempfile
import time
from experiments.native_modality_v14.machine.transport import Terminal, FirmwareTerminal, save, restore
from experiments.native_modality_v14.study.guest import one, ok, select
from .machine.graphics import graphical
from .study.run import acquire, stats, elapsed
from .study.garden import garden

def expenses(factory,out):
    summary=dict(boots=[],requests=[],events=[],frames=[],paints_ms=[],latency_ms=[])
    def frame(t):
        dest=out/f"expenses-{len(summary['frames'])+1:02}.ppm"
        t.shot(dest)
        summary['frames'].append(dest.name)
        summary['paints_ms'].append(one(ok(t,'/stats'),'PAINT15')[0]/t.cycles_per_ms)

    @contextmanager
    def opened(name):
        with factory() as t:
            summary['boots'].append(t.boot_ns/1e6)
            try:
                yield t
            finally:
                with gzip.open(out/(name+'.json.gz'),'wt') as f:
                    json.dump(t.transcript,f)
                keys=[r['line'] for r in t.transcript if r['direction']=='keyboard']
                summary[name+'_input']={'lines':len(keys),'keystrokes':sum(len(k)+1 for k in keys)}

    def keys(t,line):
        rows=t.type_line(line)
        assert one(rows,"DONE")[0]==0,(line,rows[-8:])
        return rows

    def request(t,text,marked):
        start=len(t.transcript)
        lines=keys(t,'/plan '+text)
        first=one(lines,'PROPOSE')
        frame(t)
        replies=[]
        while select(lines,'ASK15'):
            assert len(replies)<3
            a,b,c,carry=one(lines,'ASK15')
            answer=carry+(a*b if marked is None or bool(c)==marked else 0)
            replies.append(answer)
            lines=keys(t,'/reply '+str(answer))
        plan=one(lines,'OFFER')
        style,event,left,right=one(lines,'VIEW15')
        assert event==1 and [left,right]==[2,0],(plan,lines)
        lines=keys(t,'/keep')
        assert one(lines,'LIVE')==plan
        summary['requests'].append(dict(text=text,first=first,installed=plan,style=style,event=event,
            replies=replies,keyboard_to_live_ms=elapsed(t,start)))
        return lines

    def results(t,lines,want):
        events=select(lines,'RESULT15')
        assert {k:result for k,rc,result,*_ in events if rc==0}==want,(lines,want)
        for event,cycles in zip(events,select(lines,'TIME15'),strict=True):
            summary['events'].append(dict(report=event[0],value=event[2],forwards=event[4],
                                          update_us=1000*cycles[0]/t.cycles_per_ms))

    with opened('expenses') as t:
        display=one(ok(t,'/inspect'),'DISPLAY')
        assert display in ([1,1,1],[2,1,1])
        summary['display']=display
        tests=ok(t,'/test')
        for tag,want in [('WORKSPACE_CHECK',[236,236]),('FRAMEBUFFER_PROTECTION',[7,7]),
                         ('WORKSPACE_PROTECTION',[7,7,7,5]),('TEST',[7,5,5,5,5,7,21,3,6,2,9])]:
            assert one(tests,tag)==want
        _,summary['acquisition']=acquire(t)
        ok(t,'/mode 4')
        keys(t,'/table 0 2 1 4')
        frame(t)
        lines=request(t,'Total unit price times quantity for all expenses. Live history.',None)
        results(t,lines,{0:0})
        for row,total in [('1250 1 1',1250),('375 2 0',2000),('-125 1 1',1875)]:
            results(t,keys(t,'/row 0 '+row),{0:total})
        frame(t)
        t.click(-100,90)
        while not t._line().startswith('DONE '): pass
        lines=request(t,'Total unit price times quantity for marked expenses only. Live bar chart.',True)
        results(t,lines,{1:1125})
        frame(t)
        lines=keys(t,'/row 0 225 2 1')
        results(t,lines,{0:2325,1:1575})
        frame(t)
        records=select(ok(t,'/export 0'),'ENTRY')
        lines=request(t,'Total unit price times quantity for unmarked expenses only. Live number.',False)
        results(t,lines,{1:750})
        assert select(ok(t,'/export 0'),'ENTRY')==records
        results(t,keys(t,'/undo'),{1:1575})
        results(t,keys(t,'/undo'),{1:750})
        ok(t,'/use 2')
        assert one(t.request('/revoke'),'DONE')[0]!=0
        assert one(t.request('/edit 0 2000 1 -1'),'DONE')[0]!=0
        assert select(ok(t,'/export 0'),'ENTRY')==records
        results(t,ok(t,'/refresh'),{1:750})
        frame(t)
        summary['work']=stats(t)
        assert summary['work']['forwards']==3
        blob=save(t)
        (out/'expenses.bin').write_bytes(blob)
    with opened('expenses-restore') as t:
        start=len(t.transcript)
        lines=restore(t,blob)
        summary['restore_ms']=elapsed(t,start)
        results(t,lines,{0:2325,1:750})
        assert select(ok(t,'/export 0'),'ENTRY')==records
        frame(t)
        lines=keys(t,'/row 0 175 2 0')
        results(t,lines,{0:2675,1:1100})
        frame(t)
        for i in range(10):
            start=len(t.transcript)
            lines=ok(t,'/refresh')
            summary['latency_ms'].append(elapsed(t,start))
            results(t,lines,{1:1100})
        summary['restored_work']=stats(t)
        assert not summary['restored_work']['forwards']
        assert all(int(r['line'].split()[5])==0 for r in t.transcript
                   if r['direction']=='guest' and r['line'].startswith('DONE '))
    return summary

def run(image,disk,firmware,out):
    out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as work:
        def recording(name):
            root=os.environ.get("REFLEX_RECORD")
            return Path(root)/name if root else None
        def direct():
            return graphical(Terminal(image,timeout=25),work,recording("expenses"))
        def uefi():
            vars=shutil.copyfile(firmware/'edk2-i386-vars.fd',Path(work)/'nvram')
            t=graphical(FirmwareTerminal(disk,firmware,vars),work,recording("garden"))
            t.timeout=25
            return t
        report={}
        for name,job,factory in [('expenses',expenses,direct),('garden',garden,uefi)]:
            report[name]=job(factory,out)
            print(name,'passed',flush=True)
            (out/'product.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for arg in ('image','disk','firmware','out'): p.add_argument(arg,type=Path)
    run(**vars(p.parse_args()))
