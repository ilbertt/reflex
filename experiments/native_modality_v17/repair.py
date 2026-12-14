"""Supplementary Boat-only numeric edit study.

Freeze all choices before evaluating any hidden case. The four starting
proposals, three example answers and R16 execution are the only program
search inputs. No alignment, teacher-forced predictions or gold edits.
Deterministic mutations are credited to search, even on a neural seed.
"""
import argparse
from collections import Counter
import hashlib
from pathlib import Path
import random
import re
import tempfile

from .evaluate import Judge, MEM, TARGET, WIDTH, machine, old, read, retrieve, valid, write

SEED=1701
ROUNDS=(48,40,40)
KEEP=4
ARMS=re.compile(r'(small|coder)-[0-9]+-(structured|lora|distill)$')


def fingerprint(rows):
    return tuple(tuple(r) for r in rows)


def proposals(models,queries,training):
    """Only free/stopped predictions or training examples enter the pools."""
    banks={key:retrieve({'prompt':prompt},training) for key,prompt,_ in queries}
    assert all(len(b)==4 for b in banks.values())
    result={'retrieval':{k:[('bank',p) for p in b] for k,b in banks.items()}}
    for path in sorted(models.glob('*/predictions.json')):
        name=path.parent.name
        if name!='guest' and not ARMS.fullmatch(name):continue
        learned={}
        for r in read(path):
            k=r['id']
            if k not in banks:continue
            if k in learned:raise ValueError('duplicate prompt identity')
            if name=='guest':
                learned[k]=[('guest',r['rows'] if r['stop'] is not None else None)]
            else:
                if len(r['free'])!=4 or len(r['stopped'])!=4:
                    raise ValueError(f'{name} requires four free trajectories')
                learned[k]=[('free',p if stop else None)
                            for p,stop in zip(r['free'],r['stopped'],strict=True)]
        if learned.keys()!=banks.keys():raise ValueError(f'incomplete {name}')
        if name!='guest':result[name]=learned
        n=1 if name=='guest' else 2
        result[name+'+bank']={k:learned[k][:n]+result['retrieval'][k][:4-n] for k in banks}
    return result


def revise(rows,i,delta):
    # Preserve old absolute branch destinations when relocating a row.
    out=[]
    for src in rows:
        row=src.copy()
        arg=TARGET.get(row[0])
        if arg is not None:
            row[arg]+=delta*int(row[arg]>=i if delta>0 else row[arg]>i)
        out.append(row)
    return out


def domain(rows,i,op,field):
    # Restrict widths and reference domains. This straight-line type hint is
    # not a proof of liveness on every path. The VM enforces dynamic types.
    if TARGET.get(op)==field:return list(range(len(rows)))
    if (op,field)==(5,2):
        return sorted({-1,0,1,2}|{r[2] for r in rows if r[0]==5})
    if (op,field)==(16,3):return [1,2]
    refs={0}
    written=set()
    for k,row in enumerate(rows[:i]):
        inst,a,b,_=row
        if inst==17:refs.discard(a)
        if inst in (4,13,14,15,17,19):continue
        written.add(a)
        if inst in (1,16) or (inst==11 and b in refs):refs.add(a)
        else:refs.discard(a)
    if MEM.get(op)==field:return sorted(refs)
    # Include registers used later too, including loop-carried values.
    for row in rows:
        for j in range(1,WIDTH[row[0]]+1):
            if TARGET.get(row[0])!=j and (row[0],j) not in ((5,2),(16,3)):
                written.add(row[j])
    written={x for x in written if 0<=x<16}
    written.add(next((j for j in range(16) if j not in written),15))
    if field==1 and op not in (4,13,15,19):return sorted(written)
    if op in (11,12):return sorted(written)
    return sorted(written-refs)


def mutate(parent,donors,rng):
    """Apply one proposal. Only the four initial trajectories supply donor rows."""
    size=len(parent)
    i=rng.randrange(size)
    op=parent[i][0]
    out=[r.copy() for r in parent]
    kind=rng.randrange(10)
    if kind<4:
        field=rng.randint(1,WIDTH[op])
        options=[v for v in domain(parent,i,op,field) if v!=parent[i][field]]
        if not options:return None
        out[i][field]=rng.choice(options)
        edit=['field',i,field,out[i][field]]
    elif kind<6:
        # Keep the destination and operands when changing compatible row families.
        families=((6,7,8,9,10,20,21),(2,5,11),(3,4,13),(18,19))
        group=next((group for group in families if op in group),())
        if not group:return None
        new=rng.choice([n for n in group if n!=op])
        out[i][0]=new
        edit=['opcode',i,new]
    elif kind==6:
        if size<=1:return None
        out=revise(out,i,-1)
        out.pop(i)
        edit=['delete',i]
    else:
        donor=rng.choice(donors).copy()
        if kind==7:
            if size>=96:return None
            i=rng.randint(0,size)
            out=revise(out,i,1)
            out.insert(i,donor)
            edit=['insert',i,donor]
        else:
            out[i]=donor
            edit=['replace',i,donor]
    return out,edit


def search(lib,execute,prompt,visible,starts):
    assert len(visible)==3 and len(starts)==4
    rng=random.Random(SEED+int.from_bytes(hashlib.sha256(prompt.encode()).digest()[:8],'little'))
    counts=Counter()
    seen=set()
    log=[]
    beam=[]
    selected=None
    start_id=None
    donors=[]
    def assess(rows,source,parent,round_no,action):
        key=fingerprint(rows)
        if key in seen:return None
        seen.add(key)
        index=len(log)
        legal=valid(lib,rows)
        exact=ran=clean=fields=error=0
        observed=[]
        if legal:
            for xs,state,y,ns in visible:
                rc,z,s,v,fuel=execute(rows,list(xs),state)
                counts['visible_runs']+=1
                counts['fuel']+=fuel
                observed.append([rc,z,s,v==xs])
                if rc:continue
                ran+=1
                exact+=int(z==y and s==ns and v==xs)
                clean+=int(v==xs)
                fields+=int(z==y)+int(s==ns)
                error+=abs(z-y)+abs(s-ns)
        else:counts['invalid']+=1
        score=(exact,ran,clean,fields,-error,int(legal))
        log.append(dict(source=source,parent=parent,round=round_no,action=action,
                        score=score,observed=observed))
        return score,-index,rows,source

    for j,(source,rows) in enumerate(starts):
        if not rows or len(rows)>96 or any(not 1<=r[0]<=21 for r in rows):continue
        # A stopped but malformed seed can be edited. It can never execute
        # unless all fields pass structural validation first.
        item=assess(rows,source,None,0,['seed',j])
        if item is None:continue
        beam.append(item)
        donors.extend(rows)
        if item[0][0]==3:
            selected=item
            start_id=j
            break
    for level,quota in enumerate(ROUNDS,1):
        if selected is not None or not beam:break
        beam=sorted(beam,reverse=True)[:KEEP]
        children=[]
        counts['rounds']+=1
        for n in range(quota*25):
            if len(children)>=quota:break
            score,neg,rows,source=beam[n%len(beam)]
            change=mutate(rows,donors,rng)
            if not change:continue
            changed,action=change
            item=assess(changed,source,-neg,level,action)
            if item is None:continue
            children.append(item)
            counts['edits']+=1
            if item[0][0]==3:
                selected=item
                break
        if not children:break
        beam+=children
    assert counts['edits']<=128 and counts['visible_runs']<=396
    return dict(starts=starts,initial_choice=start_id,history=log,work=dict(counts),
                answers=3 if counts['visible_runs'] else 0,
                selected=None if selected is None else selected[2],
                chosen_index=None if selected is None else -selected[1],
                origin=None if selected is None else selected[3])


def summarize(records):
    picked=[r for r in records if r['selected'] is not None]
    initial=[r for r in picked if r['initial_choice'] is not None]
    repaired=[r for r in picked if r['initial_choice'] is None]
    def correct(items):return sum(r['hidden']['status']=='ok' for r in items)
    return dict(n=len(records),initial_installs=len(initial),initial_correct=correct(initial),
                correct=correct(picked),wrong=len(picked)-correct(picked),
                abstain=len(records)-len(picked),edit_installs=len(repaired),
                edit_correct=correct(repaired),edit_wrong=len(repaired)-correct(repaired),
                correct_origin={s:correct([r for r in picked if r['origin']==s])
                                for s in ('bank','guest','free')},
                answers=sum(r['answers'] for r in records),
                **{k:sum(r['work'].get(k,0) for r in records)
                   for k in ('visible_runs','edits','invalid','fuel','rounds')})


def run(pairs,models,out):
    records=read(pairs)
    training=[dict(prompt=r['prompt'],rows=r['rows']) for r in records if r['split']=='train']
    queries=[(r['id'],r['prompt'],r['cases'][:3]) for r in records if r['split']=='test']
    assert len(set(q[0] for q in queries))==len(queries) and queries
    pools=proposals(models,queries,training)
    out.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory() as work:
        so=Path(work)/'bridge.so'
        lib=old.build(so)
        execute=machine(so)
        # All choices precede any access to the private target or later cases.
        details={name:[dict(id=k,**search(lib,execute,prompt,cases,starts[k]))
                       for k,prompt,cases in queries] for name,starts in pools.items()}
        targets={r['id']:r for r in records if r['split']=='test'}
        summary={}
        for name,rows in details.items():
            for record in rows:
                judge=Judge(lib,execute,targets[record['id']])
                p=record['selected']
                record['hidden']=judge.hidden(p) if p is not None else dict(status='abstain')
            summary[name]=summarize(rows)
            print(name,summary[name],flush=True)
    import json
    (out/'repair-detail.json').write_text(json.dumps(details,sort_keys=True,separators=(',',':'))+'\n')
    write(out/'repair.json',summary)


if __name__=='__main__':
    if not __debug__:raise SystemExit('Enable assertions')
    parser=argparse.ArgumentParser()
    for arg in ('pairs','models','out'):parser.add_argument(arg,type=Path)
    run(**vars(parser.parse_args()))
