"""One historical guest request for numerical decision attribution, plus hard-budget regressions."""
import argparse
import gzip
import json
from pathlib import Path
from experiments.native_modality_v11.study.guest import transaction,select
from experiments.native_modality_v11.study.oracle import candidate_answer
from experiments.native_modality_v12.study.panel import cases
from experiments.native_modality_v12.study.verifier import Judge
from ..machine.transport import Terminal
from .readout import analyze

def run(image,out):
    out.mkdir(parents=True,exist_ok=True)
    case=next(c for c in cases() if c['id']=='04.primary')
    with Terminal(image) as term:
        for cmd in ('/reset','/synth 2','/ask 3','/limits 10000 0','/trace 1'):term.request(cmd)
        start=len(term.transcript)
        tx=transaction(term,case['prompt'],lambda q:candidate_answer(case['rows'],q))
        serial=term.transcript[start:]
        result=analyze(serial,Judge(case))
        assert result['queues'] and result['options']>result['queues']
        assert result['rank_differs_from_fixed']
        with gzip.open(out/'historical-queue.json.gz','wt') as f:json.dump(dict(serial=serial,tx=tx),f,separators=(',',':'))
        (out/'historical-queue-readout.json').write_text(json.dumps(result,indent=2)+'\n')
        guards=[]
        for cap,time in [(1,0),(0,1)]:
            for cmd in ('/reset','/synth 2',f'/limits {cap} {time}'):term.request(cmd)
            tx=term.request(case['prompt']);work=select(tx,'BUDGET_WORK')
            assert select(tx,'ABSTAIN') and len(work)==1 and not select(tx,'INSTALL')
            assert work[0][3] and (not cap or work[0][0]<=cap)
            state=select(term.request('/inspect'),'STATE')
            assert state[0][1]==0
            guards.append(dict(cap=cap,ms=time,work=work[0],active=select(tx,'ACTIVE_TICKS')[0][0],
                               overshoot=select(tx,'OVERSHOOT_TICKS')[0][0],state=state[0]))
    (out/'budget-guards.json').write_text(json.dumps(guards,indent=2)+'\n')
    print({k:v for k,v in result.items() if k!='decisions'},guards,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--image',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();run(a.image,a.out)
