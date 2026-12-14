"""Disconnected guest acceptance panel. Only frozen requests and answers go in."""
from contextlib import contextmanager
import gzip
import hashlib
import json
import mmap
import os
from pathlib import Path
import struct
import sys
import tempfile

from ...native_modality_v14.machine.transport import Terminal
from ...native_modality_v9.boot_assets import region
from ...native_modality_v14.study.guest import ok, one, select
from ...native_modality_v15.machine.graphics import graphical
from ...native_modality_v16.storage.crash import kill
from ...native_modality_v16.storage.disk import attach, create
from ...native_modality_v17.guest.demo import keys, num, state
from ...native_modality_v17.corpus.build import engines
from .goals import cases, reference, PANEL, CONTROL, REPLIES, test_witnesses
from reflex.graph import lower, edit


def request(item, change=False):
    mode = '/change19' if change else '/new19'
    return f"{mode} 0 0 {num(REPLIES[item['goal']])} {item['prompt']}"


def graph(t):
    lines = ok(t, '/object 0')
    info = one(lines, 'GRAPH19')
    actions, rows = select(lines, 'ACTION19'), select(lines, 'ROW19')
    assert len(actions) == info[3]
    assert bool(actions) == bool(rows) == bool(info[1])
    return dict(info=info, actions=actions, rows=rows)


@contextmanager
def boot(elf, disk, out, name):
    with tempfile.TemporaryDirectory() as work:
        t = attach(Terminal(elf, timeout=60), disk)
        with graphical(t,work,recording=out/'frames') as guest:
            try:
                yield guest
            finally:
                with gzip.open(out/(name+'.json.gz'),'wt') as f:
                    json.dump(t.transcript,f)
                assert '-nic' in t.command and t.command[t.command.index('-nic')+1]=='none'
                for row in t.transcript:
                    if row['direction']!='guest':
                        assert not row['line'].startswith(('/rebind19','/save','/block ',
                            '/restore','/program ','/task ','/load ','/plan ','/oracle ','/graph '))


def attempt(t, item, change):
    old = graph(t)
    before, sched = state(t)
    raw, status = keys(t, request(item,change), None)
    observed = one(raw,'NATIVE19')
    model = one(raw,'MODEL19')
    assert model[1:] == [1024,48,16,122]
    assert not any(select(raw,k) for k in ('NATIVE17','NATIVE18','DRAFT16','ACTIVE16'))
    slot, col, mode, n, decoder, invalid, calls, edited, pointers, corrected, ready = observed
    assert (slot,col,mode,calls)==(0,0,int(change),sched[3]+1)
    ptr = select(raw,'PTR19')
    delta,fix = select(raw,'EDIT19'),select(raw,'FIX19')
    assert len(ptr)==pointers and len(delta)==edited and len(fix)==corrected
    for pc,field,producer,op,kind,handle in ptr:
        assert 0<=producer<pc<48 and 1<=field<=3 and 0<=handle<15
        assert 1<=op<=25 and kind in (0,1)
    assert ready == (status==0)
    assert graph(t)==old and state(t)[0]==before
    actions, rows = select(raw,'ACTION19'), select(raw,'ROW19')
    assert len(actions)==n
    admission = None
    if ready:
        reply, admission = keys(t,'/admit '+str(item['reply']),None)
        assert bool(select(reply,'ACTIVE16'))==(admission==0)
    after = graph(t)
    if admission==0:
        assert after['actions']==actions and after['rows']==rows
        assert after['info'][2]==old['info'][2]+1
        assert not change or (edited and old['actions'] and old['actions']!=actions)
    else:
        assert after==old and state(t)[0]==before
    return dict(goal=item['goal'],prompt=item['prompt'],observations=observed,
                model=model,pointer_receipts=ptr,changes=delta,correction=fix,
                status=status,admission=admission,initial=select(raw,'BEFORE19'),
                effects=select(raw,'EFFECT19'),actions=actions,rows=rows,
                edit=change,prior=old,installed=after,job=state(t)[0],
                inference_ms=one(raw,'INFER19')[0]/t.cycles_per_ms,
                checks_ms=one(raw,'CHECK19')[0]/t.cycles_per_ms)


def persist(t, gen):
    lines,_ = keys(t,'/persist')
    assert one(lines,'DISK16')[:3]==[1,gen,0]


def append(t, row):
    before,sched = state(t)
    keys(t,'/row 0 '+num(row))
    if before[1]:
        assert state(t)[0][3]==1
        ok(t,'/batch 1')
    now,after = state(t)
    assert after[2:4]==sched[2:4] and now[3]==0
    return now


def dialogue(elf, out, requests):
    dest = out/requests[0]['goal']
    dest.mkdir(exist_ok=False, parents=True)
    disk = create(dest/'disk.raw')
    records = [[6,13,1],[-2,14,0],[4,15,1],[0,16,0],[3,17,0]]
    attempts = []
    for i, item in enumerate(requests):
        with boot(elf,disk,dest,'request'+str(i)) as t:
            if not i:
                assert not graph(t)['actions'] and not state(t)[0][1]
                ok(t,'/pause')
                keys(t,'/table 0 1 1 4')
                for row in records:
                    keys(t,'/row 0 '+num(row))
            else:
                assert state(t)[1][3]==0 and graph(t)==attempts[-1]['installed']
            assert select(ok(t,'/export 0'),'ENTRY')==records
            t.shot(dest/f'{i}-start.ppm')
            initial_state = state(t)[0][5]
            a = attempt(t,item,bool(i))
            a['input'] = [r[0] for r in records]
            a['initial_state'] = initial_state
            t.shot(dest/f'{i}-draft.ppm')
            records.append([-6,18+i,1])
            a['append'] = append(t,records[-1])
            assert graph(t)==a['installed']
            persist(t,2*i+1)
            kill(t)
        with boot(elf,disk,dest,'restart'+str(i)) as t:
            assert one(ok(t,'/disk'),'DISK16')[:3]==[1,2*i+1,0]
            assert select(ok(t,'/export 0'),'ENTRY')==records
            assert graph(t)==a['installed'] and state(t)[0]==a['append']
            if i:
                ok(t,'/previous')
                assert graph(t)==a['prior']
                ok(t,'/recover')
                assert graph(t)==a['installed']
            records.append([9,23+i,1])
            a['post_boot'] = append(t,records[-1])
            a['restored_forwards'] = state(t)[1][3]
            assert a['restored_forwards']==0 and graph(t)==a['installed']
            t.shot(dest/f'{i}-restored.ppm')
            persist(t,2*i+2)
            kill(t)
        attempts.append(a)
    return attempts


def score(a, run):
    # Runs after the complete live panel. No results return to any guest.
    goal = a['goal']
    a['correct'] = False
    if not a['observations'][4]:
        initial = a['initial'] or a['actions']
        for pc,field,producer,op,kind,handle in a['pointer_receipts']:
            assert initial[pc][field]==handle
            assert initial[producer][:2]==[op,handle]
            assert all(row[0]!=23 for row in initial[producer+1:pc])
        if a['edit']:
            replay = a['prior']['actions']
            for command in a['changes']:
                replay = edit(replay,command)
            assert replay==initial
        if a['correction']:
            assert edit(initial,a['correction'][0])==a['actions']
    if not a['rows']:
        assert a['admission']!=0
        return
    host = lower(a['actions'])
    checks = 0
    sample = list(cases())
    for xs,s in sample:
        y,ns = reference(goal,xs,s)
        got = run(a['rows'],xs,s)
        assert run(host,xs,s)[:4]==got[:4]
        if got[:4]==(0,y,ns,xs) and got[4]<=4096:
            checks+=1
        elif 'failure' not in a:
            a['failure'] = dict(input=[xs,s],expected=[y,ns],observed=got)
    a['hidden'] = [checks,len(sample)]
    xs, s = a['input'][:], a['initial_state']
    ok = True
    for field,extra in [('job',[]),('append',[-6]),('post_boot',[9])]:
        xs.extend(extra)
        answer,s = reference(goal,xs,s)
        ok &= a[field][5:8]==[s,answer,0]
    if goal=='calls':
        ok &= sum(r[0]==12 for r in a['actions'])>=2
    if goal in ('third','prefix'):
        ok &= sum(r[0]==23 for r in a['actions'])>=2
    a['correct'] = bool(a['admission']==0 and checks==len(sample) and ok)


def seal(elf):
    # Identify the resident model in the actual executable before first boot.
    # The only host reads of this region are for byte integrity.
    magic=struct.pack('<4sIII',b'R19S',1,96,48)
    count=(1024+1024*96+49*96+96*96+96+122*96+122+
           3*16*96+3*16+49*16+26*16+96*(96+122+12)+96+123*96+123)
    size=16+4*count
    start,n=region(elf)
    with elf.open('rb') as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as data:
        pos=data.find(magic,start,start+n)
        assert pos>=start and data.find(magic,pos+1,start+n)<0 and pos+size<=start+n
        sha=hashlib.sha256(data[pos:pos+size]).hexdigest()
    if 'REFLEX_V19_STUDENT' in os.environ:
        assert hashlib.sha256(Path(os.environ['REFLEX_V19_STUDENT']).read_bytes()).hexdigest()==sha
    return dict(sha256=sha,bytes=size,protocol_sha256=hashlib.sha256(
        Path(__file__).with_name('panel.json').read_bytes()).hexdigest())


def main(elf, out):
    if not __debug__:
        raise SystemExit('enable assertions')
    out.mkdir(parents=True,exist_ok=False)
    report = dict(panel=[],control=[],seal=seal(elf))
    (out/'seal.json').write_text(json.dumps(report['seal'],sort_keys=True)+'\n')
    dest = out/'guest-demo.json'
    for items in ([PANEL[0]], [PANEL[1]], [PANEL[2]], [PANEL[3]], PANEL[4:], CONTROL):
        section = 'control' if items==CONTROL else 'panel'
        report[section].extend(dialogue(elf,out,items))
        dest.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
    with tempfile.TemporaryDirectory() as work:
        run = engines(Path(work))[0]
        report['witnesses'] = test_witnesses(run)
        for a in report['panel']+report['control']:
            assert a['model'][0]==report['seal']['bytes']
            score(a,run)
            print(a['goal'],a['correct'],a.get('hidden'),a['admission'],flush=True)
    primary=report['panel']
    report['successes']=sum(a['correct'] for a in primary)
    report['wrong_installs']=sum(a['admission']==0 and not a['correct'] for a in primary)
    report['gate']=bool(report['successes']>=4 and not report['wrong_installs']
        and any(a['correct'] for a in primary[:2])
        and any(a['correct'] and (a['edit'] or a['observations'][9]) for a in primary))
    dest.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
