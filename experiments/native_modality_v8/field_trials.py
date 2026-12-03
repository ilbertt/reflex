"""Real guest installs on independent language and the five-second causal controls."""
import argparse
import gzip
import json
from pathlib import Path
import time

from experiments.native_modality_v7.lifecycle.device import LifecycleDevice
from experiments.native_modality_v7.learning.corpus import Law
from experiments.native_modality_v7.learning.study import reference,score
from .demo import INDEPENDENT,nums
from .machine.transport import Terminal


def run(images,data,out):
    corpus=json.loads(gzip.decompress((data/"intent/corpus.json.gz").read_bytes()))
    jobs=[(r["id"],r["prompt"],Law(**r["law"])) for r in corpus["kimi"]]
    jobs.append(("regression",INDEPENDENT,Law(1,10,0,20,5000,4)))
    records=[]
    for arm in ("baseline","normalized","improved"):
        for name,prompt,law in jobs:
            with Terminal(images/(arm+".elf")) as term:
                start=time.monotonic_ns()
                lines=term.request(prompt)
                packets=nums(lines,"PACKET")
                dev,_=LifecycleDevice().transaction(packets)
                assert dev and nums(lines,"DONE")==[[0,1,1]]
                fields=nums(lines,"FIELDS")[0]
                action=nums(lines,"ACTION")[0]
                assert tuple(action)==dev.decide(fields)
                callback=None
                if not action[0] and 0<action[3]<=60000:
                    callback=nums([term.wait_event(timeout=65)],"EVENT")[0]
                    at_timer=(*fields[:6],callback[2],fields[7],2,*fields[9:])
                    assert tuple(callback[3:7])==dev.decide(at_timer) and callback[7]==1
                verdict=score(dict(law=vars(law),revision=0),packets)
                records.append(dict(arm=arm,id=name,prompt=prompt,exact=verdict["exact"],events=dev.program.events,
                                    intended_events=law.events,packets=packets,fields=fields,action=action,
                                    intended_action=reference(law,fields),callback=callback,
                                    input_through_last_observation_ms=(time.monotonic_ns()-start)/1e6,
                                    tsc_per_ms=term.cycles_per_ms))
    out.mkdir(parents=True,exist_ok=True)
    (out/"live-language.json").write_text(json.dumps(records,indent=2,sort_keys=True)+"\n")
    for arm in ("baseline","normalized","improved"):
        cases=[r for r in records if r["arm"]==arm]
        print(arm,"Kimi",sum(r["exact"] for r in cases[:-1]),"/6; five-second age",cases[-1]["action"][3],cases[-1]["exact"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("images","data","out"):p.add_argument("--"+arg,type=Path,required=True)
    a=p.parse_args()
    run(a.images,a.data,a.out)
