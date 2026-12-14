"""Compact release measurements from independently rescored runs."""
import hashlib
import json
from pathlib import Path
import sys
from .score import read


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def summarize(root, live, destination):
    models = root/'models'
    corpus = read(root/'pairs.json')
    test = {t['id']:t for t in corpus if t['split']=='test'}
    score = read(root/'scored/score.json')
    report = dict(test=len(test), families=len({t['family'] for t in test.values()}),
                  cases=sum(len(t['public'])+len(t['hidden']) for t in corpus),
                  pairs_sha256=digest(root/'pairs.json'), models={}, score=score)
    # Archived latency is a measurement from RunPod. Do not mix it with Boat times.
    for file in sorted(models.rglob('metrics.json')):
        r = read(file)
        folder = file.parent
        name = folder.name
        assert r['pairs_sha256']==report['pairs_sha256']
        records = read(folder/'predictions.json')
        if 'unchanged' in r:
            assert r['gate_pass'] and r['unchanged']==len(records)
            assert all(p['before']==p['after'] for p in records)
            assert r['lm_head_calls_native']==r['generate_calls_native']==r['text_decodes_native']==0
            stats = {k:r[k] for k in ('unchanged','requests','prefill_seconds','steps','peak_allocated_bytes')}
            for arm in ('symbolic','hierarchy'):
                assert digest(folder/(arm+'.safetensors'))==r[arm]['sha256']
                stats[arm] = r[arm]
            if name.endswith('-full'):
                for arm in ('symbolic','hierarchy','interactive'):
                    samples = [c for p in records if p['id'] in test for c in p[arm]]
                    stats[arm+'_generated'] = len(samples)
                    stats[arm+'_edits'] = sum('edit' in c for c in samples)
                    stats[arm+'_public_checks'] = sum(len(c['tests']) for c in samples)
        else:
            assert digest(folder/'adapter.safetensors')==r['adapter_sha256']
            if r['arm']!='text':
                assert r['lm_head_calls']==r['text_decodes']==r['generate_calls']==0
            stats = {k:r[k] for k in ('free_seconds','batched_steps','trajectories','steps',
                     'peak_allocated_bytes','losses','cache_seconds') if k in r}
        report['models'][name] = stats
    assert len(report['models'])==9
    fit = read(models/'guest/fit.json')
    assert digest(models/'guest/guest.bin')==fit['sha256']
    report['guest'] = dict(train=len(fit['included']),last=fit['history'][-1])
    for name,row in read(live/'graph/guest-demo.json').items():
        report['guest'][name] = dict(success=row['workflow_correct'],restored_forwards=row['restored_forwards'],
            after_append=row['post_boot'][6],checks=[a['checks'] for a in row['attempts']])
    report['storage'] = read(live/'retention/retention.json')
    report['devices'] = read(root/'devices.json')['methods']
    destination.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')


if __name__=='__main__':
    summarize(*map(Path,sys.argv[1:]))
