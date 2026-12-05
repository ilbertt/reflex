"""Independently replay counterfactual receipts on six fixed past requests."""
import argparse
import gzip
import json
from pathlib import Path
from experiments.native_modality_v10.bench.panel import cases
from experiments.native_modality_v11.study.guest import transaction
from experiments.native_modality_v11.study.oracle import candidate_answer
from ..machine.transport import Terminal

def receipts(tx,serial):
    found=[];survivors=[];answers=[];pending=None
    for i,r in enumerate(serial):
        fields=r['line'].split()
        if not fields:continue
        if fields[0]=='SURVIVORS':survivors=list(map(int,fields[1:]))
        if fields[0]=='COUNTERFACT':
            row=list(map(int,fields[1:]))
            alt=[list(map(int,x['line'].split()[1:])) for x in serial[i+1:i+1+row[-1]]]
            assert all(x['line'].startswith('COUNTERFACT_ROW ') for x in serial[i+1:i+1+row[-1]])
            pending=row,alt,survivors[:]
        if fields[0]=='QUESTION':
            q=list(map(int,fields[2:]));idx=int(fields[1]);answer=tx['questions'][idx]['answer']
            if pending:
                row,alt,alive=pending
                assert len(alive)==row[1] and alive[0]==row[0]
                assert all(candidate_answer(alt,prior)==result for prior,result in answers)
                state=[candidate_answer(tx['candidates'][k]['rows'],q) for k in alive]
                assert all(v==tuple(row[6:8]) for v in state)
                assert candidate_answer(alt,q)==tuple(row[8:10])!=state[0]
                found.append(dict(prior_answers=len(answers),survivors=len(alive),probe=q,common=state[0],
                                  counterfactual=row[8:10],actual=answer,contradicts_consensus=tuple(answer)!=state[0]))
                pending=None
            if answer is not None:answers.append((q,tuple(answer)))
    assert not pending
    return found

def run(image,out):
    out.mkdir(exist_ok=True,parents=True);report=[]
    with Terminal(image) as term:
        for case in cases():
            if case['author']!='lead' or case['id'].split('.')[0] not in ('01','02','03','05','06','10'):continue
            for cmd in ('/reset','/synth 0','/ask 3','/limits 4096 0'):term.request(cmd)
            start=len(term.transcript)
            tx=transaction(term,case['prompt'],lambda q:candidate_answer(case['rows'],q))
            serial=term.transcript[start:];found=receipts(tx,serial)
            with gzip.open(out/(case['id']+'.json.gz'),'wt') as f:json.dump(dict(tx=tx,serial=serial,witnesses=found),f)
            report.append(dict(id=case['id'],witnesses=found,installed=bool(tx['selected']),questions=len(tx['questions'])))
    (out/'witnesses.json').write_text(json.dumps(report,indent=2)+'\n')
    print(len(report),'requests',sum(len(r['witnesses']) for r in report),'independently verified counterfactuals')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--image',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();run(a.image,a.out)
