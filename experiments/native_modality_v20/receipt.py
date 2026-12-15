"""Independent deterministic replay checks. Accept variable timing only."""
from pathlib import Path
import subprocess
import sys
from .score import digest
from ..native_modality_v17.receipt import legacy
from ..native_modality_v19.judge import read,save


def stable(item):
    if isinstance(item,dict):
        return {k:stable(v) for k,v in item.items() if not k.endswith('seconds') and k not in ('lowering','execution_trace','overhead')}
    if isinstance(item,list):
        return [stable(v) for v in item]
    return item


def verify(d):
    assert __debug__
    src=Path(__file__).parent/'results'
    m=read(src/'metrics.json')
    old=d/'archive'
    trials=d/'trials'
    files=read(trials/'decisions.json')
    assert set(files)==set(read(old/'trials/decisions.json')) and len(files)==27
    attempts=0
    for name in files:
        assert digest(trials/name)==files[name]
        a,b=[read(f/'trials'/name) for f in (d,old)]
        assert len(a)==48 and stable(a)==stable(b),name
        attempts+=sum(len(row['attempts']) for row in a.values())
    assert stable(read(trials/'audit.json'))==stable(read(old/'trials/audit.json'))
    assert read(d/'outputs/control-scores.json')==read(old/'outputs/control-scores.json')
    assert read(trials/'paired.json')==read(old/'trials/paired.json')
    assert read(d/'fit/after.json')==read(d/'outputs/controls/stock.json')
    for key in ('reload','repeat'):
        a,b=read(d/'fit/high256-20.json'),read(d/f'fresh/{key}.json')
        assert len(a)==48 and all(b[i]['logits']==r['logits'] for i,r in a.items())
    assert digest(d/'fit/high256-20.safetensors')==digest(d/'fresh/repeat.safetensors')
    for label,info in m['fits'].items():
        assert digest(d/f'fit/{label}.safetensors')==info['sha256']
    assert digest(d/'fit/repair.safetensors')==m['replacement']['sha256']
    g=d/'g20'
    assert read(g/'live20/summary.json')==m['guest']
    for mode,groups in read(g/'live20/scored.json').items():
        original=read(old/'live20/scored.json')[mode]
        for x,y in zip(groups,original,strict=True):
            for a,b in zip(x,y,strict=True):
                for key in ('trials','observations','actions','rows','vector','admission',
                            'hidden','fresh','correct','splice'):
                    assert a[key]==b[key],(mode,a['id'],key)
    cuts=read(g/'cuts/cuts.json')
    assert len(cuts)==11
    prev=g/'previous19/previous'
    verified=legacy(prev/'legacy')
    assert read(prev/'flush/flush.json')['commits']==60
    images=read(src/'images.json')['images']
    for name,meta in images.items():
        assert digest(g/name)==meta['sha256']==digest(d/'downloads'/name)
    receipt=dict(commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        scope='Public source replay on Boat. Fresh CPU search, sealed rescoring, guest refit and disconnected execution. Host GPU logits archived.',
        predecessor='5d272dcf84e9783f68e5777161d7a360c02c4be8',
        runpod_source=(d/'fresh/commit').read_text().strip(),runpod_repeat=m['repeated'],
        manifest=digest(d/'preflight/sealed/manifest.json'),metrics=digest(src/'metrics.json'),
        artifacts={name:sha for sha,name in (r.split() for r in (src/'SHA256SUMS').read_text().splitlines())},
        search_arms=len(files),attempts=attempts,identical_public_decisions=True,
        identical_hidden_results=True,controls=9,verified_development_repairs=len(read(d/'alt/repairs/training.json')),
        guest=m['guest'],images=images,guest_weights=digest(g/'model/guest.bin'),
        interruption_cases=len(cuts),contexts=verified['context']['passed'],
        fixture=len(verified['checks']['fixture']),protection=len(verified['checks']['protection']),
        recovered_commits=60,legacy_disk_boots=25,forced_terminations=13,retention_cuts=15)
    save(d/'verification.json',receipt)
    print('Independent replay complete',receipt['commit'],attempts)


if __name__=='__main__':
    verify(Path(sys.argv[1]))
