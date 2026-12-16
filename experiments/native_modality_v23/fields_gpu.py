"""Post-lock teacher diagnostics per decoder family. RunPod only."""
from pathlib import Path
import sys
import torch
from ..native_modality_v17.train import run
from ..native_modality_v22.model import detach,pad,prefix
from ..native_modality_v22.gpu import MODELS,backbone,random_model,teacher,read
from ..native_modality_v22.representation import encode
from .train import load,predict
from .plans import CENTRAL


@torch.no_grad()
def main(inputs,gen,out):
    out.mkdir()
    base,tok=backbone(MODELS['small'])
    test=read(inputs/'guided/guided.json')
    words={r['id']:r['prompt'] for r in read(inputs/'direct/public-test.json')}
    for r in test:
        r['prompt']=words[r['id']]
    for arm in CENTRAL:
        if arm=='random':
            base=random_model(base)
        net=load(base,tok,gen/f'{arm}-23')
        if arm=='A':
            from .machine import graph
            results={}
            for batch in run.chunks(test,12):
                for r in batch:
                    r['actions']=graph(r['tape'])
                states=pad(prefix(base,tok,[r['source'] for r in batch]))
                stats=teacher(net,states,batch)
                results.update({r['id']:s for r,s in zip(batch,stats,strict=True)})
            run.save(out/'A-T3.json',results)
        else:
            for task in ('T3','T7')+(('T1','R1','R2','R3') if arm=='D' else ()):
                run.save(out/f'{arm}-{task}.json',predict(net,tok,test,task,'teacher'))
        detach(base)
        del net
        print(arm,flush=True)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
