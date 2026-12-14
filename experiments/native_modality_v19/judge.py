"""Independent paired scoring for Boat. Never run textual output as Python."""
from collections import Counter
import json
from math import comb
from pathlib import Path
import random
import re
import time

from reflex.graph import lower
from .bench import canonical, text_run


def read(path):
    return json.loads(Path(path).read_bytes())


def save(path, obj):
    Path(path).write_text(json.dumps(obj, allow_nan=False, sort_keys=True, indent=2)+'\n')


def paired(left, right, seed=1900, samples=4000):
    """Task bootstrap, descriptive only for correlated goals and multiple comparisons."""
    assert set(left)==set(right) and left
    delta = [int(left[k])-int(right[k]) for k in sorted(left)]
    a,b = delta.count(1),delta.count(-1)
    n = a+b
    sign = min(1.,2*sum(comb(n,k) for k in range(min(a,b)+1))/(2**n))
    rng = random.Random(seed)
    trials = sorted(sum(rng.choices(delta,k=len(delta)))/len(delta) for _ in range(samples))
    return dict(n=len(delta),wins=a,losses=b,difference=sum(delta)/len(delta),
                interval95=[trials[samples//40],trials[-samples//40-1]],exact_two_sided=sign)


def nearest(request, training, limit=4):
    def terms(sentence):
        return set(re.findall('[0-9a-z]+',sentence.lower()))
    query = terms(request)
    def key(item):
        vocab = terms(item['request'])
        return -len(query & vocab)/max(len(query | vocab),1), item['id']
    found = []
    for item in sorted(training,key=key):
        if item['actions'] not in found:
            found.append(item['actions'])
        if len(found)==limit:
            break
    return found


class Judge:
    def __init__(self, executor, training):
        self.run = executor
        self.exact = {tuple(map(tuple,p['actions'])) for p in training}
        self.skeletons = {canonical(p['actions']) for p in training}
        self.coarse = {canonical(p['actions'],True) for p in training}

    def classify(self, actions):
        if tuple(map(tuple,actions)) in self.exact:
            return 'training_duplicate'
        if canonical(actions) in self.skeletons:
            return 'layout_or_literals'
        if canonical(actions,True) in self.coarse:
            return 'operator_variant'
        return 'unseen_dependency_structure'

    def score_one(self, proposal, task):
        text = 'text' in proposal
        ticks = time.perf_counter()
        status = dict(valid=False,public=False,correct=False,passed=0,public_calls=0,
                      hidden_calls=0,fuel=0,failure=None,source='text' if text else 'native')
        if not text:
            try:
                if not proposal.get('stopped',True):
                    raise ValueError('missing stop')
                if len(proposal['actions'])>96:
                    raise ValueError('action budget')
                code = lower(proposal['actions'])
            except ValueError as exc:
                status.update(failure=str(exc),public_seconds=time.perf_counter()-ticks,hidden_seconds=0)
                return status
            status['valid'] = True
            status['source'] = self.classify(proposal['actions'])
        for split in ('public','hidden'):
            if split=='hidden':
                ticks = time.perf_counter()
            cases=task[split]
            assert len(cases)==(3 if split=='public' else 40)
            passed = 0
            for index,(xs,s,*truth) in enumerate(cases):
                if text:
                    got = list(text_run(proposal['text'],xs.copy(),s))
                    if split=='public' and index==0:
                        status['valid'] = got[0]>=0
                else:
                    *got, used = self.run(code,xs,s)
                    status['fuel'] += used
                status[split+'_calls']+=1
                if got==truth:
                    passed+=1
                elif status['failure'] is None:
                    status['failure']=dict(split=split,index=index,actual=got,expected=truth)
            status['passed']+=passed
            status[split+'_seconds']=time.perf_counter()-ticks
            status[split]=passed==len(cases)
        status['correct']=status['public'] and status['hidden']
        return status

    def panel(self, task, candidates):
        assert len(candidates)<=4
        checks=[self.score_one(c,task) for c in candidates]
        elapsed,passes,calls=0.,0,0
        for c,r in zip(candidates,checks):
            elapsed+=c.get('seconds',0.)+r['public_seconds']
            passes+=c.get('passes',0)
            calls+=r['public_calls']
            r.update(cumulative_seconds=elapsed,passes=passes,calls=calls)
        assert calls<=12
        return dict(id=task['id'],cohort=task['cohort'],checks=checks)


def select(record, cap=4, seconds=None):
    """A public failure may prompt another try. Hidden information cannot."""
    used = []
    for row in record['checks'][:cap]:
        if seconds is not None and row['cumulative_seconds']>seconds:
            break
        used.append(row)
        if row['public']:
            break
    last = used[-1] if used else {}
    selected = last.get('public',False)
    return dict(correct=bool(selected and last['correct']),wrong=bool(selected and not last['correct']),
                abstain=not selected,proposals=len(used),executions=last.get('calls',0),
                passes=last.get('passes',0),coverage=any(r['correct'] for r in used),
                selected=len(used)-1 if selected else None,seconds=last.get('cumulative_seconds',0.))


def summary(panel, cap=4, seconds=None):
    rows = [select(r,cap,seconds) for r in panel]
    stats = {key:sum(row[key] for row in rows) for key in
             ('correct','wrong','abstain','executions','proposals','passes','seconds','coverage')}
    stats.update(n=len(rows),available=sum(any(c['correct'] for c in p['checks'][:cap]) for p in panel))
    assert stats['correct']+stats['wrong']+stats['abstain']==len(rows)
    return stats


def compare(panels, baseline):
    report={}
    for name,panel in panels.items():
        by_id={r['id']:r for r in panel}
        assert len(by_id)==len(panel)==48
        assert Counter(r['cohort'] for r in panel)==dict(A=8,B=8,C=16,D=8,E=8)
        controls={r['id']:r for r in panels[baseline]}
        assert by_id.keys()==controls.keys()
        sections={}
        for cohort in ('all','A','B','C','D','E'):
            subset=[r for r in panel if cohort=='all' or r['cohort']==cohort]
            def successes(index):
                return {r['id']:select(index[r['id']])['correct'] for r in subset}
            sections[cohort]=dict(first=summary(subset,1),four=summary(subset),
                                  half_second=summary(subset,seconds=.5),two_seconds=summary(subset,seconds=2),
                                  paired=paired(successes(by_id),successes(controls)))
        report[name]=sections
    return report
