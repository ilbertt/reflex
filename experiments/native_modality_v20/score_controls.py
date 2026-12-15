"""Paired v19 and offline text controls. No model output runs as Python."""
from collections import Counter
import hashlib
from itertools import islice
import json
from pathlib import Path
import sys
import tempfile

from reflex.graph import lower
from ..native_modality_v17.corpus.build import engines
from ..native_modality_v18.bench import text_run
from ..native_modality_v19.controls import chain, suggestions
from ..native_modality_v19.judge import nearest, read
from .execute import truth
from .text_judge import check

TEXT = ('stock','adapted','coder','strong')
NATIVE = ('pointer','combined')
PUBLIC = ('id','request','public')
CAP = 64


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, obj):
    with path.open('x') as out:
        json.dump(obj,out,separators=(',',':'),sort_keys=True,allow_nan=False)
    print(path.name,sha(path),flush=True)


def by_id(rows):
    result = {r['id']:r for r in rows}
    require(result and len(result)==len(rows),'empty or duplicate ids')
    return result


def view(task):
    return {k:task[k] for k in PUBLIC}


def controls(inputs, public):
    """No hidden argument. Generate the same ordered lists in either phase."""
    digests, arms = {}, {}
    for name in (*TEXT,*NATIVE,'history'):
        path = inputs/(name+'.json')
        if not path.exists():
            continue
        digests[name] = sha(path)
        rows = read(path)
        if name=='history':
            bank = [r for r in rows if r.get('split','train')=='train']
            require(bool(bank),'empty history')
            for label in ('retrieval','deterministic','composition'):
                arms[label] = {}
            for key,task in public.items():
                request = task['request']
                hits = nearest(request,bank,CAP)
                arms['retrieval'][key] = [dict(actions=g) for g in hits]
                arms['deterministic'][key] = [
                    dict(actions=hits[0]), *islice(suggestions(hits[0]),CAP-1)]
                arms['composition'][key] = [dict(actions=g) for g in chain(request,bank)]
            continue
        indexed = by_id(rows)
        require(indexed.keys()==public.keys(),f'{name} panel mismatch')
        arms[name] = {}
        for key,row in indexed.items():
            items = row['text'] if name in TEXT else row['candidates']
            require(isinstance(items,list) and len(items)<=CAP,'candidate budget')
            if name in TEXT:
                require(all(isinstance(x,str) for x in items),'expected text list')
            else:
                require(all('actions' in x for x in items),'expected native actions')
            arms[name][key] = items
    require(bool(arms),'no control input files')
    return digests, arms


def probe(vm, candidate, cases):
    if isinstance(candidate,str):
        n, status = check(candidate,cases)
        # One charge per attempted example, even when the parser rejects it.
        return dict(status=status, calls=min(n+1,len(cases)), steps=0)
    actions = candidate['actions']
    try:
        require(candidate.get('stopped',True),'missing stop')
        require(len(actions)<=96,'action budget')
        code = lower(actions)
    except ValueError as exc:
        return dict(status='invalid/'+str(exc),calls=0,steps=0)
    steps = 0
    for i,case in enumerate(cases,1):
        got = vm(code,*case[:2])
        steps += got[-1]
        if got[:4]!=truth(case):
            status = 'fault/'+str(got[0]) if got[0] else 'wrong'
            return dict(status=status,calls=i,steps=steps)
    return dict(status='correct',calls=len(cases),steps=steps)


def legacy(source, cases):
    # Frozen v19 diagnostic, including its limitations with early exits and
    # intermediate overflow in sum(). Never used to rescue a v20 decision.
    for case in cases:
        got = text_run(source,*case[:2])
        if got[0]<0:
            return 'unsupported'
        if tuple(got)!=truth(case):
            return 'wrong'
    return 'correct'


def survivor(statuses):
    return next((j for j,s in enumerate(statuses,1) if s=='correct'),None)


def selection(vm, candidates, task):
    records = [probe(vm,c,task['public']) for c in candidates]
    return dict(attempts=records,selected=survivor(r['status'] for r in records))


def score(vm, candidates, task, decision, text):
    checks = decision['attempts']
    ranks = [j for j,r in enumerate(checks,1) if r['status']=='correct']
    selected = decision['selected']
    after = {str(j):probe(vm,candidates[j-1],task['hidden']) for j in ranks}
    wins = [j for j in ranks if after[str(j)]['status']=='correct']
    status = 'abstain' if selected is None else 'correct' if selected in wins else 'wrong'
    row = dict(status=status,cohort=task['cohort'],selected=selected,
               correct_ranks=wins,first=wins[0] if wins else CAP+1,
               candidates=len(candidates),public_ranks=ranks,
               public_calls=sum(r['calls'] for r in checks),
               public_steps=sum(r['steps'] for r in checks),
               public_status=[r['status'] for r in checks],hidden=after)
    if text:
        public = [legacy(c,task['public']) for c in candidates]
        previous = survivor(public)
        hidden = {str(j):legacy(c,task['hidden']) for j,c in enumerate(candidates,1)
                  if public[j-1]=='correct'}
        old = 'abstain' if previous is None else (
            'correct' if hidden[str(previous)]=='correct' else 'wrong')
        row['v19'] = dict(status=old,selected=previous,public_status=public,hidden=hidden)
    return row


def aggregate(rows):
    stats = dict(n=len(rows),correct=sum(r['status']=='correct' for r in rows),
                 wrong=sum(r['status']=='wrong' for r in rows),
                 abstain=sum(r['status']=='abstain' for r in rows),
                 coverage=sum(bool(r['correct_ranks']) for r in rows),
                 candidates=sum(r['candidates'] for r in rows),
                 public_calls=sum(r['public_calls'] for r in rows),
                 public_steps=sum(r['public_steps'] for r in rows),
                 public_status=Counter(s for r in rows for s in r['public_status']),
                 hidden_status=Counter(h['status'] for r in rows for h in r['hidden'].values()),
                 selected_by_rank={k:sum(r['status']=='correct' and r['selected']<=k for r in rows)
                                   for k in (1,4,16,32,64)})
    if rows and 'v19' in rows[0]:
        stats.update(v19_correct=sum(r['v19']['status']=='correct' for r in rows),
                     v19_public=Counter(s for r in rows for s in r['v19']['public_status']),
                     judge_pairs=Counter(r['v19']['status']+'->'+r['status'] for r in rows))
    return stats


def evaluate(public_path,inputs,selected,private=None,out=None):
    raw = by_id(read(public_path))
    require(all(set(r)==set(PUBLIC) or r.get('cohort')=='K' for r in raw.values()),
            'only calibration can include hidden fields in the public file')
    public = {i:view(t) for i,t in raw.items()}
    digests, arms = controls(inputs,public)
    lock = selected/'controls.json'
    with tempfile.TemporaryDirectory() as work:
        vm = engines(Path(work))[0]
        chosen = {name:{i:selection(vm,arm[i],t) for i,t in public.items()}
                  for name,arm in arms.items()}
        frozen = dict(public=sha(public_path),inputs=digests,decisions=chosen)
        if private is None:
            selected.mkdir(parents=True,exist_ok=True)
            write(lock,frozen)
            return
        require(frozen==read(lock),'changed inputs or public decisions')
        # First access to private labels occurs strictly after public replay.
        tasks = by_id(read(private))
        require(public=={i:view(t) for i,t in tasks.items()},'private/public mismatch')
        require(all(t['hidden'] and t['public'] for t in tasks.values()),'missing cases')
        groups = sorted({t['cohort'] for t in tasks.values()})
        labels = groups+['all']
        if set(groups)==set('ABCDE'):
            labels.extend(['BC','ABCDE'])
        metrics, audit = {}, {}
        for name,arm in arms.items():
            audit[name] = {i:score(vm,arm[i],t,chosen[name][i],name in TEXT)
                           for i,t in tasks.items()}
            metrics[name] = {label:aggregate([r for r in audit[name].values()
                                              if label=='all' or r['cohort'] in label])
                             for label in labels}
            print(name,metrics[name]['all']['correct'],len(tasks),flush=True)
        write(out,dict(metrics=metrics,rows=audit,lock_sha256=sha(lock),private_sha256=sha(private)))


if __name__=='__main__':
    if len(sys.argv) not in (4,6):
        raise SystemExit('score_controls PUBLIC INPUTS SELECTED [PRIVATE OUT]')
    evaluate(*map(Path,sys.argv[1:]))
