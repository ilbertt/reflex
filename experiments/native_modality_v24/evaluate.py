"""Independent Boat driver. Never import this or the panel on the model host."""
from argparse import ArgumentParser
from pathlib import Path
import hashlib
import json
import shutil
import statistics
import time

from .wire import Machine,Refused,TYPES
from .session import Session
from .service import Remote
from .oracle import evaluate
from .panel.judge import check,check_rows


class Disabled:
    """Fixed first alternative, same masks, no learned choices."""
    def connect(self): pass
    def cancel(self): pass
    def choose(self,messages,choices,cancel):
        return dict(index=0,ms=0,prefill=0,reused=0,ids=list(range(len(choices))),scores=[0]*len(choices))


def write(path,record):
    tmp=path.with_suffix('.partial')
    tmp.write_text(json.dumps(record,allow_nan=False,sort_keys=True,indent=2)+'\n')
    tmp.replace(path)


def act(session,op,**params):
    session.act(dict(op=op,revision=session.view['revision'],**params))


def projected(s,rows,expected):
    """Simulate only visible user inputs against the actual numerical draft."""
    from datetime import date
    out=dict(s)
    types=[TYPES.index(c['type']) for c in s['columns']]
    ids=[c['id'] for c in s['columns']]
    numerical=[]
    for row in rows:
        if len(row)!=len(ids):
            raise ValueError('width')
        data=[]
        for t,x in zip(types,row):
            if t==2:
                if type(x)!=str or len(x)>16 or not x.isascii():
                    raise ValueError('text')
                data.append(0)
            elif t==3:
                d=date.fromisoformat(x)
                data.append(d.year*10000+d.month*100+d.day)
            else:
                if type(x)!=int:
                    raise ValueError('type')
                data.append(x)
        numerical.append(data)
    if s['tape'] and ('result' in expected or s['event']==1):
        tape=[[o,ids.index(v) if o==1 else v] for o,v in s['tape']]
        value=evaluate(tape,numerical,types,s['modeCode'],s['seed'],s['month'])
        out['result']=value
        t=s['threshold']
        out['red']={0:False,12:value<t,13:value==t,14:value>t}[s['cmp']]
    return out


def probe(session,task,rows):
    errors=[]
    before=session.view
    assert not session.connected
    for goal in task['hidden']:
        rows=rows+[goal['row']]
        try:
            act(session,'append',values=goal['row'])
            if before['event']==0:
                act(session,'invoke')
        except (ValueError,TypeError) as e:
            errors.append(str(e))
            break
        s=session.view
        errors.extend(check(s,goal)+check_rows(s,rows))
        if any(before[k]!=s[k] for k in ('columns','event','size','position','tape','threshold','cmp')):
            errors.append('mutated configuration')
    return dict(ok=not errors,errors=errors,observed=session.view)


def run_task(task,elf,root,provider,relabel=False,transcript=None):
    root.mkdir()
    disk=root/'live.raw'
    report=dict(id=task['id'],novel=task.get('novel',False),complete=False,
                first=False,incorrect_installs=0,turns=[],attempts=[],events=[])
    rows=[]
    with Machine(elf,disk,202612) as guest:
        session=Session(guest,provider,'live')
        session.handles=[527,191,788,302,933,402] if relabel else None
        act(session,'connect')
        path=root/'record.json'
        for turn in task['turns']:
            if 'select' in turn:
                ids=[session.view['columns'][j]['id'] for j in turn['select']]
                act(session,'select',ids=ids)
                report['events'].append(dict(select=ids))
            if 'point' in turn:
                act(session,'point',position=turn['point'])
            outcome=dict(attempts=[],success=False)
            report['turns'].append(outcome)
            prior=guest.state()
            expected=turn['expect']
            public=rows+turn.get('append',[])
            request=transcript if transcript and turn.get('voice') else turn['ask']
            for attempt in range(3):
                if attempt==1 and not session.error:
                    continue
                if attempt==2:
                    if not turn.get('clarify'):
                        break
                    request=turn['ask']+' '+turn['clarify']
                elif attempt==1:
                    request=request+' Machine feedback: '+session.error
                started=time.monotonic_ns()
                act(session,'ask',text=request)
                item=session.trace[-1]
                item['stage']=['first','feedback','clarification'][attempt]
                report['attempts'].append(item)
                outcome['attempts'].append(len(report['attempts'])-1)
                if turn.get('abort'):
                    end=time.monotonic()+3
                    while not item['decisions'] and session.worker.is_alive() and time.monotonic()<end:
                        time.sleep(.005)
                    active=session.worker.is_alive()
                    act(session,'cancel',tx=item['tx'])
                    session.worker.join(10)
                    assert guest.state()==prior
                    outcome.update(success=active,interrupted=True)
                    report['events'].append(dict(request=request,actions=item['actions'],abort=True))
                    break
                session.worker.join(90)
                if session.worker.is_alive():
                    act(session,'cancel',tx=item['tx'])
                    item['timeout']=True
                    break
                if session.status!='preview':
                    assert guest.state()==prior
                    continue
                try:
                    candidate=projected(session.view,public,expected)
                    reasons=check(candidate,expected)+check_rows(candidate,rows)
                    if 'title' in turn and candidate['title'].casefold()!=turn['title'].casefold():
                        reasons.append('title')
                    if candidate['event']==2:
                        reasons.append('unsolicited timer')
                except (ValueError,TypeError,IndexError) as e:
                    reasons=[str(e)]
                item['visible_rejection']=reasons
                if reasons:
                    act(session,'cancel',tx=item['tx'])
                    assert guest.state()==prior
                    continue
                act(session,'confirm',tx=item['tx'])
                report['events'].append(dict(request=request,actions=item['actions']))
                try:
                    for row in turn.get('append',[]):
                        act(session,'append',values=row)
                        report['events'].append(dict(append=row))
                    if 'result' in expected and session.view['event']==0 and session.view['tape']:
                        act(session,'invoke')
                        report['events'].append(dict(invoke=True))
                    errors=check(session.view,expected)+check_rows(session.view,public)
                except (ValueError,TypeError) as e:
                    errors=[str(e)]
                outcome.update(success=not errors,errors=errors,stage=item['stage'],
                               elapsed_ms=(time.monotonic_ns()-started)/1e6)
                if errors:
                    report['incorrect_installs']+=1
                rows=public
                break
            write(path,report)
            if not outcome['success']:
                report['abstention']=not report['incorrect_installs']
                break
        act(session,'disconnect')
        report['events'].append(dict(disconnect=True))
        report['committed']=guest.state()
        report['sync_ms']=guest.elapsed
        if len(report['turns'])==len(task['turns']) and all(r['success'] for r in report['turns']):
            saved=root/'checkpoint.raw'
            # Every save is guest-flushed. Never copy a disk while an append is pending.
            shutil.copyfile(disk,saved)
            report['offline']=probe(session,task,rows)
            with Machine(elf,saved,202612) as cold:
                other=Session(cold)
                new=other.view
                same=all(new[k]==report['committed'][k] for k in
                    ('title','columns','rows','revision','tape','result','red','modeCode','event','size','position'))
                report['cold']=probe(other,task,rows)
            report['complete']=same and report['offline']['ok'] and report['cold']['ok']
            report['incorrect_installs']+=int(not report['complete'])
            report['first']=report['complete'] and all(len(r['attempts'])==1 for r in report['turns'])
        write(path,report)
        return report


def summarize(records):
    attempts=[t for r in records for t in r['attempts']]
    def timing(values):
        items=sorted(values)
        return dict(n=len(items),median=statistics.median(items),p95=items[(95*len(items)-1)//100]) if items else None
    data={key:timing(t[key] for t in attempts if key in t) for key in
        ('first_model_ms','acknowledgment_ms','first_visible_ms','complete_ms','interrupt_ms')}
    data['action_ack_ms']=timing(t for r in attempts for t in r['ack_ms'])
    data['sync_ms']=timing(t for r in records for t in r['sync_ms'])
    choices=[v for t in attempts for v in t['decisions']]
    data['decision_ms']=timing(t['ms'] for t in choices)
    return dict(sessions=len(records),complete=sum(r['complete'] for r in records),
                first=sum(r['first'] for r in records),attempts=len(attempts),decisions=len(choices),
                incorrect_installs=sum(r['incorrect_installs'] for r in records),
                abstained=sum(r.get('abstention',False) for r in records),
                candidate_novel=sum(r['complete'] and r['novel'] for r in records),
                stages={k:sum(t.get('stage')==k and t['success'] for r in records for t in r['turns'])
                        for k in ('first','feedback','clarification')},
                tokens={k:sum(t[k] for t in choices) for k in ('prefill','reused')},timing=data)


def main():
    parser=ArgumentParser()
    parser.add_argument('elf',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--port',type=int,default=8241)
    parser.add_argument('--disabled',action='store_true')
    parser.add_argument('--relabel',action='store_true')
    parser.add_argument('--speech-wav',type=Path)
    parser.add_argument('--voice-model',type=Path)
    parser.add_argument('--panel',type=Path,default=Path(__file__).parent/'panel/frozen.json')
    args=parser.parse_args()
    args.out.mkdir()
    panel=json.loads(args.panel.read_bytes())
    provider=Disabled() if args.disabled else Remote(args.port)
    transcript=None
    if args.speech_wav:
        from .app import Voice
        if not args.voice_model:
            parser.error('Supply a local Vosk model')
        transcript=Voice(args.voice_model).text(args.speech_wav.read_bytes())
        write(args.out/'transcription.json',dict(text=transcript,synthetic=True))
        if not transcript.strip():
            raise ValueError('No recognized words. Do not substitute reference text.')
    records=[]
    for i,task in enumerate(panel):
        record=run_task(task,args.elf,args.out/f'case-{i:02}',provider,args.relabel,transcript)
        print(i,record['first'],record['complete'],record['incorrect_installs'],flush=True)
        records.append(record)
        summary=summarize(records)
        summary['panel_sha256']=hashlib.sha256(args.panel.read_bytes()).hexdigest()
        write(args.out/'metrics.json',summary)


if __name__=='__main__':
    main()
