"""Offline steward. Open the private panel only after public decisions freeze."""
from collections import Counter
import hashlib
from pathlib import Path
import sys
import tempfile

from reflex.graph import lower
from reflex.regions import build
from ..native_modality_v17.corpus.build import engines
from ..native_modality_v19.bench import canonical
from ..native_modality_v19.judge import paired, read, save
from .corpus import topology
from .execute import choose, exact

PREFIXES = (1,4,16,32,64)
MILLIS = (10,100,1000,10000)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lock(root, names):
    files = sorted(path.relative_to(root) for name in names for path in (root/name).glob('*.json')
                   if path.name!='starts.json')
    assert files and all(path.parts[0] in names and '..' not in path.parts for path in files)
    target = root/'decisions.json'
    if target.exists():
        raise FileExistsError(target)
    save(target,{str(path):digest(root/path) for path in files})
    print(digest(target))


def replay(vm, task, record, known):
    attempts = record['attempts']
    selected = record['selected']
    assert selected == choose(attempts)
    correct, distinct, stages = [], set(), Counter()
    unseen = None
    status = 'abstain'
    dependency = None
    for i,a in enumerate(attempts):
        v = tuple(a['v'])
        assert v not in distinct
        distinct.add(v)
        obs = a['obs']
        stages['invalid'] += int(not obs['valid'])
        if not obs['valid']:
            try:
                build(v)
            except ValueError:
                continue
            raise AssertionError('spurious invalid candidate')
        graph = build(v)
        code = lower(graph)
        stages['lowering'] += obs['compile_seconds']
        stages['execution_trace'] += obs['run_trace_seconds']
        stages['public_queries'] += obs['calls']
        stages['faults'] += len(obs['faults'])
        stages['steps'] += obs['steps']
        # Check the whole public trace against the uninstrumented VM.
        outcomes = [vm(code,*case[:2]) for case in task['public']]
        assert [x for item in outcomes for x in item[:3]] == obs['signature']
        assert all(got[3]==case[0] for got,case in zip(outcomes,task['public']))
        passed = exact(vm,code,task['public'])
        assert passed == (obs['passcount']==obs['total'])
        if not passed:
            continue
        ok = exact(vm,code,task['hidden'])
        if ok:
            correct.append(i)
        if i==selected:
            status = 'correct' if ok else 'wrong'
            shape = topology(graph)
            dependency = canonical(graph) in known['dep']
            if ok and shape not in known['flow'] and not dependency:
                unseen = hashlib.sha256(repr(shape).encode()).hexdigest()
    first = correct[0] if correct else None
    seconds = (record['overhead']+attempts[first]['seconds']) if first is not None else None
    return dict(status=status,first=first+1 if first is not None else 65,
                first_seconds=seconds,selected=None if selected is None else selected+1,
                correct_ranks=[i+1 for i in correct],novel=unseen,known_dependencies=dependency,
                candidates=len(distinct),expanded=record['expanded'],proposed=record['proposed'],
                exhausted=record['exhausted'],seconds=record['overhead']+record['seconds'],
                inference=record['inference'],overhead=record['overhead'],costs=dict(stages))


def aggregate(rows):
    n = len(rows)
    if not n:
        return {'n':0}
    hits = [r for r in rows if r['status']=='correct']
    return dict(n=n,correct=len(hits),wrong=sum(r['status']=='wrong' for r in rows),
                abstain=sum(r['status']=='abstain' for r in rows),
                unique_new_shapes=len({r['novel'] for r in hits if r['novel']}),
                coverage=sum(r['first']<=64 for r in rows),
                capped_mean=sum(r['first'] for r in rows)/n,
                total_seconds=sum(r['seconds'] for r in rows),
                expansions=sum(r['expanded'] for r in rows),proposed=sum(r['proposed'] for r in rows),
                candidates=sum(r['candidates'] for r in rows),
                exhausted=sum(r['exhausted'] for r in rows),
                inference=sum(r['inference'] for r in rows),
                costs=dict(sum((Counter(r['costs']) for r in rows),Counter())),
                selected_by_rank={k:sum(r['selected']<=k for r in hits) for k in PREFIXES},
                discovered_by_rank={k:sum(r['first']<=k for r in rows) for k in PREFIXES},
                selected_by_ms={k:sum(1000*r['first_seconds']<=k for r in hits) for k in MILLIS})


def summarize(root, sealed, training, v19):
    files = read(root/'decisions.json')
    assert all(digest(root/name)==sha for name,sha in files.items())
    assert digest(sealed/'private.json')==read(sealed/'manifest.json')['sha256']['private.json']
    tasks = {r['id']:r for r in read(sealed/'private.json')}
    assert len(tasks)==48
    history = [r['actions'] for r in read(v19) if r['split']=='train']
    for group in ('low','high','dev'):
        history.extend(build(t['v']) for t in read(training/(group+'.json')))
    known = dict(dep={canonical(g) for g in history},flow={topology(g) for g in history})
    splits = {key:[i for i,t in tasks.items() if t['cohort'] in key]
              for key in ('A','B','C','D','E','BC','ABCDE')}
    if (sealed/'correction-witnesses.json').exists():
        audit = read(sealed/'correction-witnesses.json')['witnesses']
        splits['strict'] = [i for i in splits['E'] if audit[i]['audit']['strict']]
    all_rows = {}
    metrics = {}
    with tempfile.TemporaryDirectory() as work:
        vm = engines(Path(work))[0]
        for path in files:
            incoming = read(root/path)
            assert set(incoming)==set(tasks)
            rows = {i:replay(vm,task,incoming[i],known) for i,task in tasks.items()}
            all_rows[path] = rows
            metrics[path] = {k:aggregate([rows[i] for i in ids]) for k,ids in splits.items()}
            print(path,metrics[path]['ABCDE']['correct'],flush=True)
    save(root/'audit.json',all_rows)
    save(root/'summary.json',metrics)
    primary = 'primary/neural_feedback.json'
    if primary in files:
        def successes(name,ids):
            return {i:all_rows[name][i]['status']=='correct' for i in ids}
        save(root/'paired.json',{name:{k:paired(successes(primary,ids),successes(name,ids))
             for k,ids in splits.items() if ids} for name in files if name!=primary})


if __name__=='__main__':
    if sys.argv[1]=='lock':
        lock(Path(sys.argv[2]),sys.argv[3:])
    else:
        assert sys.argv[1]=='score'
        summarize(*map(Path,sys.argv[2:]))
