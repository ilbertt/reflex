"""Audit numerical traces, frozen outcomes and visible timings without model access."""
import json
from pathlib import Path
import statistics
import sys
from .evaluate import summary, signature, write
from ..native_modality_v24.evaluate import summarize

ARMS=('numerical','blind','unscoped','v24','shuffle','disabled','repeat25')
BASE=Path(__file__).parent


def read(path):
    return json.loads(path.read_bytes())


def quantile(values):
    seq=sorted(values)
    if seq:
        return dict(n=len(seq),median=round(statistics.median(seq),3),p95=round(seq[(95*len(seq)-1)//100],3))


def validate(trace):
    for d in trace['decisions']:
        scores=d['scores']
        assert d['index']==scores.index(max(scores))
        assert len(set(d['ids']))==len(scores)==len(d['options'])
    if 'committed' in trace:
        assert trace['committed']['revision']==trace['before']['revision']+1
        assert trace['committed']['tx']==0


def analyze(root):
    arms={}
    records={}
    for arm in (*ARMS,'historical'):
        rows=[read(f) for f in sorted((root/arm).glob('case-*/record.json'))]
        records[arm]=rows
        assert len(rows)==(12 if arm=='historical' else 24)
        for r in rows:
            for t in r['attempts']:
                validate(t)
        if arm=='historical':
            arms[arm]=summarize(rows)
            arms[arm]['successes']=[r['id'] for r in rows if r['complete']]
        else:
            assert summary(rows)==read(root/arm/'metrics.json')
            arms[arm]=summary(rows)
    primary=records['numerical']
    same=sum(signature(a)==signature(b) for a,b in zip(primary,records['repeat25'],strict=True))
    events=[t for r in primary if r['group']=='events' and r['complete'] for t in r['attempts'] if 'committed' in t]
    def graph(s):
        return [(f['id'],f['modeCode'],f['seed'],f['tape'],f['lowering']) for f in s['functions']]
    changes=sum(graph(t['before'])!=graph(t['committed']) for t in events)
    attempts=[t for r in primary for t in r['attempts'] if 'first_visible_ms' in t]
    simple=[t for t in attempts if len(t['actions'])==1 and 'committed' in t]
    timing=read(root/'film25/timings.json')
    traces=read(root/'film25/trace.json')
    for t in traces:
        validate(t)
    turns=timing['turns']
    assert len(turns)==len(traces)==4
    paint={k:quantile(t[k] for t in turns if k in t)
           for k in ('first_visible_ms','guest_to_visible_ms','preview_ms')}
    paint['typed_first_ms']=quantile(turns[j]['first_visible_ms'] for j in (0,3))
    paint['speech_ms']=quantile(timing['transcribe'])
    paint['undo_ms']=quantile(timing['undo'])
    paint['cancel_ms']=quantile(t['ack_ms'] for t in timing['interrupt'])
    paint['cancel_visible_ms']=quantile(t['visible_ms'] for t in timing['interrupt'])
    return dict(arms=arms,repeat_identical=same,event_commits=len(events),event_graph_changes=changes,
                decision_to_mutation_ms=quantile(t['first_visible_ms']-t['first_model_ms'] for t in attempts),
                simple_preview_ms=quantile(t['complete_ms'] for t in simple),browser=paint,
                source=(root/'fresh-hash').read_text().strip())


if __name__=='__main__':
    write(Path(sys.argv[2]),analyze(Path(sys.argv[1])))
