"""Blind inference, public preview review, then disconnected cumulative probes."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
from ..native_modality_v24.controller import Controller as Original
from ..native_modality_v24.evaluate import Disabled, act, summarize, write
from ..native_modality_v24.service import Remote
from .controller import Controller
from .session import Session
from .wire import Machine, Refused, row_words
from .panel import judge
from .guest.smoke import transact


class Legacy(Original):
    """The original controller sees the first slot and the original vocabulary."""
    def turn(self,text,state,history,point,stage,*args):
        fid=state['functions'][0]['id'] if state['functions'] else 10
        def single(s):
            f=next((x for x in s['functions'] if x['id']==fid),None)
            return dict(s,**(f or {}), selected=[i for i in s['selected'] if i>=100])
        def adapt(a,label):
            if a[0] not in (10,11,16):
                a=[a[0],fid,*a[1:]]
            return single(stage(a,label))
        return super().turn(text,single(state),history,point,adapt,*args)


class Recorded(Disabled):
    """Replay actual decisions including rejected attempts. Require identical menus."""
    def __init__(self,r):
        self.items=[d for t in r['attempts'] for d in t['decisions']][::-1]

    def choose(self,messages,choices,cancel):
        d=self.items.pop()
        assert choices==d['options'] and messages[-1]['content'].endswith(d['question'])
        assert d['index']==d['scores'].index(max(d['scores']))
        return d.copy()


def shuffle(task):
    lookup={i:109-i for i in range(10,100)}
    lookup.update({1001+j:i for j,i in enumerate([542,318,970,517,401,209])})
    for a in task['setup']:
        a[1]=lookup[a[1]]
        if a[0]==13 and a[2] in (1,23,24):
            a[3]=lookup[a[3]]
    task['select']=[lookup[i] for i in task['select']]


def seed(m,task):
    s=transact(m,task['setup'])
    for row in task['rows']:
        s=m.request([6,s['revision'],0,*row_words(s,row)])
    for a in task['setup']:
        if a[0]==12:
            s=m.request([7,s['revision'],0,a[1]])
    task['_before']=m.request([5,s['revision'],0,*task['select']])


def stable(s):
    return {k:s[k] for k in ('revision','title','columns','rows','functions',
                              'lastCreated','lastInvoked','lastModified')}


def case(task,arm,provider,elf,dest):
    dest.mkdir()
    if arm=='shuffle':
        shuffle(task)
    r=dict(id=task['id'],group=task['group'],attempts=[],turns=[],complete=False,
           first=False,incorrect_installs=0,novel=False,clarifications=0)
    with Machine(elf,dest/'session.raw',202612) as guest:
        seed(guest,task)
        s=Session(guest,provider,'live')
        s.controller=Legacy if arm=='v24' else type('Arm',(Controller,),dict(arm=arm))
        act(s,'connect')
        for index,t in enumerate(task['turns']):
            passed=False
            for key in ['request','clarify']:
                if key=='clarify':
                    if r['clarifications']:
                        break
                    r['clarifications']+=1
                before=s.view
                act(s,'ask',text=t[key])
                s.worker.join(100)
                item=s.trace[-1]
                item['stage']='first' if key=='request' else 'clarification'
                r['attempts'].append(item)
                if s.worker.is_alive():
                    act(s,'cancel',tx=item['tx'])
                    raise TimeoutError(task['id'])
                if s.status=='preview':
                    item['accepted']=judge.acceptable(task,index,s.view)
                    if item['accepted']:
                        act(s,'confirm',tx=item['tx'])
                        assert judge.acceptable(task,index,s.view)
                        passed=True
                        break
                    act(s,'cancel',tx=item['tx'])
                assert stable(guest.state())==stable(before)
            r['turns'].append(dict(success=passed,stage=item['stage']))
            if not passed:
                r['abstention']=True
                break
        act(s,'disconnect')
        r['committed']=s.view
        act(s,'restart')
        assert stable(s.view)==stable(r['committed'])
        r.update(cold=s.view,probes=[])
        if passed:
            try:
                for row in task['hidden']:
                    act(s,'append',values=row)
                    auto=s.view
                    for f in auto['functions']:
                        act(s,'invoke',id=f['id'])
                    r['probes'].append([auto,s.view])
            except Refused as e:
                r['fault']=e.status
            r['complete']=judge.final(task,r['cold'],r['probes'])
            r['first']=r['complete'] and not r['clarifications']
            r['incorrect_installs']=int(not r['complete'])
        r['sync_ms']=guest.elapsed
    write(dest/'record.json',r)
    return r


def signature(r):
    return [r[k] for k in ('id','complete','first','incorrect_installs','turns','probes')]+[
        stable(r['committed']),[[i['index'] for i in a['decisions']] for a in r['attempts']],
        [[t.get(k) for k in ('actions','error','accepted','refused')] for t in r['attempts']]]


def summary(records):
    metrics=summarize(records)
    metrics.pop('candidate_novel')
    metrics.update(panel=judge.DIGEST,clarifications=sum(r['clarifications'] for r in records),
                   groups={g:sum(r['complete'] for r in records if r['group']==g)
                           for g in ('references','events','conditional','personal')},
                   successes=[r['id'] for r in records if r['complete']])
    return metrics


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('elf',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--port',type=int,default=8241)
    parser.add_argument('--arm',choices=['numerical','v24','blind','unscoped','disabled','shuffle'],default='numerical')
    parser.add_argument('--limit',type=int,default=24)
    parser.add_argument('--replay',type=Path)
    parser.add_argument('--fixture-check',action='store_true')
    a=parser.parse_args()
    if not __debug__ or hashlib.sha256(judge.PANEL.read_bytes()).hexdigest()!=judge.DIGEST:
        raise ValueError('Panel changed or assertions disabled')
    records=[]
    a.out.mkdir()
    for i,task in enumerate(json.loads(judge.PANEL.read_bytes())[:a.limit]):
        name=f'case-{i:02}'
        if a.fixture_check:
            with Machine(a.elf,a.out/(name+'.raw'),202612) as m:
                seed(m,task)
                print(task['id'],'ready',flush=True)
            continue
        if a.replay:
            archived=json.loads((a.replay/name/'record.json').read_bytes())
            provider=Recorded(archived)
        else:
            provider=Disabled() if a.arm=='disabled' else Remote(a.port)
        result=case(copy.deepcopy(task),a.arm,provider,a.elf,a.out/name)
        if a.replay:
            assert not provider.items and signature(archived)==signature(result),name
        print(result['id'],result['first'],result['complete'],result['incorrect_installs'],flush=True)
        records.append(result)
        write(a.out/'metrics.json',summary(records))


if __name__=='__main__':
    main()
