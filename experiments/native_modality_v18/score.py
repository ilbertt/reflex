"""Boat-only independent rescore. Hidden outcomes never rank a proposal."""
import ctypes
import json
import sys
import tempfile
from pathlib import Path
from collections import defaultdict
from reflex.graph import edit, lower
from ..native_modality_v17.corpus.build import engines
from ..native_modality_v17.evaluate import retrieve, valid
from .bench import text_run


def read(path):
    return json.loads(path.read_bytes())


def alternatives(actions):
    # Deterministic one-site search over scalar binary operators. No task IDs.
    for i, (op, *args) in enumerate(actions):
        if op in (6, 7, 8, 9, 10, 20, 21):
            for replacement in (6, 7, 8, 9, 10, 20, 21):
                if replacement != op:
                    yield actions[:i] + [[replacement, *args]] + actions[i+1:]


def judge(program, task, run, lib, text=False):
    if not text and not valid(lib, program):
        return dict(valid=False, public=False, correct=False, cases=0, fuel=0, failure='invalid')
    first = None
    steps = 0
    flags = []
    for case in task['public'] + task['hidden']:
        xs, s, *expected = case
        if text:
            got = text_run(program, xs.copy(), s)
        else:
            *got, used = run(program, xs, s)
            steps += used
        flags.append(expected == got)
        if expected != got and first is None:
            first = dict(case=len(flags)-1, observed=got, expected=expected)
    return dict(valid=not text or text_run(program, task['public'][0][0].copy(),
                                          task['public'][0][1])[0] != -1,
                public=all(flags[:4]), correct=all(flags), cases=sum(flags), fuel=steps, failure=first)


def score(pairs, models, out):
    out.mkdir(exist_ok=False, parents=True)
    corpus = read(pairs)
    train = [dict(p, prompt=p['request']) for p in corpus if p['split']=='train']
    tasks = {p['id']:p for p in corpus if p['split']=='test'}
    assert len(tasks)==16
    details = defaultdict(dict)
    with tempfile.TemporaryDirectory() as work:
        run, _, _ = engines(Path(work))
        lib = ctypes.CDLL(str(Path(work)/'machine.so'))

        def panel(key, t, programs, text=False, passes=None, latency=None):
            assert 0 < len(programs) <= 4 and t['id'] not in details[key]
            records = [judge(p, t, run, lib, text) for p in programs]
            choice = next((i for i,r in enumerate(records) if r['public']), None)
            details[key][t['id']] = dict(candidates=records, selected=choice, passes=passes,
                                         seconds=latency, correct=choice is not None and records[choice]['correct'])

        banks = {}
        for ident, t in tasks.items():
            banks[ident] = retrieve(dict(prompt=t['request']), train)
            panel('memory', t, banks[ident])
            panel('oracle', t, [lower(t['actions'])])
        for path in sorted(models.glob('*-full')):
            model = path.name
            raw = read(path/'predictions.json')
            assert len(raw) == len({r['id'] for r in raw}) == 20
            for record in raw:
                t = tasks.get(record['id'])
                if t is None:
                    continue
                assert record['before'] == record['after']
                panel(model+'/stock', t, [record['before']], True, latency=record['before_seconds'])
                for arm in ('symbolic','hierarchy','interactive'):
                    candidates = record[arm]
                    rows = []
                    for c in candidates:
                        try:
                            code = lower(c['actions']) if c['stopped'] else None
                        except ValueError:
                            code = None
                        assert code == c['rows']
                        rows.append(code)
                    key = model+'/'+arm
                    panel(key, t, rows, passes=sum(c['passes'] for c in candidates),
                          latency=sum(c['elapsed'] for c in candidates))
                    checks = details[key][t['id']]['candidates']
                    assert [r['public'] for r in checks] == [c['public'] for c in candidates]
                    if arm == 'hierarchy':
                        panel(key+'+memory', t, rows[:2]+banks[t['id']][:2])
        for path in sorted((models/'baseline').glob('*/predictions.json')):
            for record in read(path):
                t = tasks.get(record['id'])
                if t is None:
                    continue
                name = path.parent.name
                if 'text' in record:
                    panel(name, t, record['text'], True)
                else:
                    panel(name, t, [p if stop else None for p,stop in zip(record['free'],record['stopped'],strict=True)])

        for ident, t in tasks.items():
            # Separate, higher search budget. Evaluate public cases only until selection.
            seeds = [next(p['actions'] for p in train if p['rows']==code) for code in banks[ident]]
            ranks = models/'small-18-full/memory.json'
            if ranks.exists():
                ranked = next(r for r in read(ranks) if r['id']==ident)
                ordered = [lower(edit(seeds[i], cmd)) for _, i, cmd in ranked['edits']]
                # Count the original top four even if a later candidate fits.
                for budget in (4, 128):
                    chosen = ordered[:budget]
                    name = 'learned_edits'+str(budget)
                    if budget == 4:
                        panel(name, t, chosen or [None], passes=ranked['passes'], latency=ranked['seconds'])
                    else:
                        winner = None
                        for program in chosen:
                            if all(list(run(program,x,s)[:4])==y for x,s,*y in t['public']):
                                winner = program
                                break
                        panel(name, t, [winner], passes=ranked['passes'], latency=ranked['seconds'])
                        details[name][ident]['rank'] = chosen.index(winner)+1 if winner else None
            examined, winner = [], None
            for seed in seeds:
                for a in [seed, *alternatives(seed)]:
                    if len(examined) == 128:
                        break
                    code = lower(a)
                    hits = sum(list(run(code,x,s)[:4]) == expected for x,s,*expected in t['public'])
                    examined.append([a,hits])
                    if hits == 4:
                        winner = code
                        break
                if winner:
                    break
            panel('synthesis128',t,[winner])
            details['synthesis128'][ident]['search'] = examined

    summary = {}
    for key, records in details.items():
        assert records.keys()==tasks.keys()
        rows = list(records.values())
        summary[key] = dict(first=sum(r['candidates'][0]['correct'] for r in rows),
                            valid=sum(r['candidates'][0]['valid'] for r in rows),
                            accepted=sum(r['selected'] is not None for r in rows),
                            solved=[i for i,r in records.items() if r['correct']],
                            feedback=sum(r['correct'] for r in rows),
                            passes=sum(r['passes'] or 0 for r in rows) if rows[0]['passes'] is not None else None,
                            seconds=sum(r['seconds'] or 0 for r in rows) if rows[0]['seconds'] is not None else None,
                            fuel=sum(c['fuel'] for r in rows for c in r['candidates']))
        print(key, summary[key])
    assert summary['oracle']['first']==16
    for name,obj in [('score',summary),('detail',details)]:
        (out/(name+'.json')).write_text(json.dumps(obj, sort_keys=True, indent=2)+'\n')


if __name__ == '__main__':
    score(*map(Path,sys.argv[1:]))
