"""Cold-read the final post-append checkpoint on a disposable disk copy."""
from pathlib import Path
import shutil
import sys
import tempfile
from ..native_modality_v19.guest.demo import boot,graph,state,one,ok
from ..native_modality_v19.judge import read,save


def check(g):
    attempts=read(g/'live23/scored.json')
    assert len(attempts)==8
    results=[]
    for j,stages in enumerate(attempts):
        a=stages[-1]
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            disk=out/'probe.raw'
            shutil.copyfile(g/f'live23/{j}/disk.raw',disk)
            with boot(g/'reflex-v23.elf',disk,out,'last') as t:
                checkpoint=one(ok(t,'/disk'),'DISK16')[:3]
                assert checkpoint==[1,2*len(stages),0],checkpoint
                assert graph(t)==a['after']
                job,sched=state(t)
                assert job==a['post_boot'] and sched[3]==0
                results.append(dict(id=a['id'],generation=checkpoint[1],forwards=sched[3],
                                    admitted=a['admission']==0))
                print(results[-1],flush=True)
    save(g/'last.json',results)


if __name__=='__main__':
    check(Path(sys.argv[1]))
