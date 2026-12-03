"""A wall-clock check of the selected model at a five-second maximum deferral."""
import argparse
import time
from pathlib import Path

from .guest import Guest
from .learning import corpus
from .learning.model import Emitter
from .learning.study import score, write


def measure(models, image):
    law=corpus.Law(1,10,0,20,5000,4)
    forms={
        "canonical":corpus.prompt(law,[0]*4,"ms",(0,1,2,3),0),
        "independent":"Give interactive requests first turn immediately. Batch other work for 20 ms while the interactive queue is empty. If it stays busy, let those jobs through after five seconds regardless. Watch new work, timers, completions, worker failures and capacity changes.",
    }
    emit=Emitter(models/"typed-42")
    result={}
    for wording,prompt in forms.items():
        fields=(3,1,2,1,0,0,0,0,1,1,1)
        with Guest(image,abi=7) as g:
            p,meta=emit(prompt,0)
            replies=[g.step(q) for q in p]
            start=time.monotonic_ns()
            action=g.observe(fields)
            event=None
            if action[-1]:
                _,event=g.wait_event(timeout=61)
            elapsed=(time.monotonic_ns()-start)/1e6
        oracle=score(dict(law=vars(law),revision=0),p)
        result[wording]=dict(prompt=prompt,packets=p,replies=replies,semantic_exact=oracle["exact"],
                             decision=action,event=event,wall_ms=elapsed,model_calls=meta["forward_passes"],
                             requested_5000=action[3]==5000,
                             released_at_5000=bool(event and event[3] and event[7]==5000))
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models",type=Path,required=True)
    p.add_argument("--image",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    result=measure(a.models,a.image)
    write(a.out,result)
    for k,r in result.items():
        print(k, r["semantic_exact"], r["decision"],r["released_at_5000"],r["wall_ms"])
