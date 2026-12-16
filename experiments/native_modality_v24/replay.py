"""Numerically replay recorded requests, including events, from a blank QEMU disk."""
from pathlib import Path
import json
import sys
import shutil
from .session import Session
from .wire import Machine
from .evaluate import act,probe,write
from .panel.judge import check_rows


def stable(s):
    return {k:s[k] for k in ('revision','title','columns','rows','tape','modeCode','seed','result',
            'red','size','position','event','period','cmp','threshold')}


def apply(machine,events):
    s=Session(machine)
    for step in events:
        if 'request' in step:
            state=s.view
            tx=state['revision']+100
            rev=state['revision']
            s.view=machine.request([1,rev,tx])
            for seq,row in enumerate(step['actions']):
                if not 10<=row[0]<=18:
                    raise ValueError('invalid replay mutation')
                s.view=machine.request([seq*256+row[0],rev,tx,*row[1:]])
            s.view=machine.request([3 if step.get('abort') else 2,rev,tx])
            if step.get('abort'):
                assert stable(s.view)==stable(state)
        elif 'append' in step:
            act(s,'append',values=step['append'])
        elif 'select' in step:
            act(s,'select',ids=step['select'])
        elif 'invoke' in step:
            act(s,'invoke')
        elif 'restart' in step:
            act(s,'restart')
        elif 'disconnect' in step:
            act(s,'disconnect')
        else:
            raise ValueError('unexpected event')
    return s


def replay(elf,panel,archive,out):
    out.mkdir()
    tasks=json.loads(panel.read_bytes())
    passed=[]
    for i,task in enumerate(tasks):
        root=out/str(i)
        root.mkdir()
        record=json.loads((archive/f'case-{i:02}/record.json').read_bytes())
        assert record['id']==task['id']
        with Machine(elf,root/'replay.raw',202612) as guest:
            session=apply(guest,record['events'])
            before=session.view
            assert stable(before)==stable(record['committed'])
            act(session,'restart')
            assert stable(before)==stable(session.view)
            if 'cold' in record:
                result=probe(session,task,before['rows'])
                assert result['errors']==record['cold']['errors']
                assert stable(result['observed'])==stable(record['cold']['observed'])
        passed.append(task['id'])
        write(out/'replayed.json',passed)
        print(task['id'],record['complete'],flush=True)
    return passed


def export_demo(panel,archive,out):
    task,=json.loads(panel.read_bytes())
    record=json.loads((archive/'case-00/record.json').read_bytes())
    if not record['complete']:
        raise ValueError('A failed session cannot be exported as a successful demo')
    events=[dict(month=record['committed']['month']),*record['events']]
    for j,item in enumerate(task['hidden']):
        events.append(dict(append=item['row']))
        if not record['committed']['event']:
            events.append(dict(invoke=True))
        if not j:
            events.append(dict(restart=True))
            events.append(dict(month=record['committed']['month']))
    write(out,events)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    if sys.argv[1]=='export':
        export_demo(*map(Path,sys.argv[2:]))
    else:
        replay(*map(Path,sys.argv[1:]))
