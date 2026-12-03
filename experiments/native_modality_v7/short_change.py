"""One fresh constructor, one short neural edit, and two autonomous guest timers."""
import argparse
from pathlib import Path
from unittest.mock import patch

from .edits.model import Editor, materialize
from .guest import Guest
from .learning.model import Emitter
from .learning.study import write
from .lifecycle.device import LifecycleDevice
from .remote import blocked

INITIAL="Run interactive jobs immediately and first. Batch remaining jobs for at least 20 ms when interactive work is idle. Override every delay at a maximum age of 80 ms. Wake on arrivals, timers, completions, resource changes and worker failure."


def demonstrate(data, image, text):
    emitter=Emitter(data/"learning/typed-42")
    editor=Editor(data/"edits/editor-42")
    local=LifecycleDevice()
    records=[]
    with Guest(image,abi=7) as g, patch("json.dumps",blocked), patch("json.loads",blocked):
        desc=g.step([6])
        assert desc == local.step([6])
        for prompt in (INITIAL,text):
            edits=None
            if local.program.revision==0:
                packets,_=emitter(prompt,0)
            else:
                edits=editor(prompt,local)
                packets=materialize(local,edits)
            new,replies=local.transaction(packets)
            if new is None:
                records.append(dict(prompt=prompt,valid=False,edits=edits,receipts=replies))
                break
            assert [g.step(p) for p in packets]==replies
            local=new
            fields=(2,0,2,1,1,0,0,0,1,1,1)
            *action,handle=g.observe(fields)
            assert tuple(action)==local.decide(fields)
            timer=None
            if handle:
                tag,timer=g.wait_event()
                assert tag==handle
                assert tuple(timer[3:7])==local.decide((*fields[:6],timer[7],0,2,1,1))
            records.append(dict(prompt=prompt,valid=True,edits=edits,packets=packets,
                                revision=local.program.revision,fields=fields,action=action,
                                timer_delay_ms=timer[1] if timer else None,
                                timer_decision=timer[3:7] if timer else None))
    return records


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--image",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--edit",default="Set the maximum wait to 73 ms.")
    a=p.parse_args()
    rows=demonstrate(a.data,a.image,a.edit)
    write(a.out,rows)
    for r in rows:
        print(r["prompt"],r.get("revision"),r.get("timer_delay_ms"),r["edits"])
