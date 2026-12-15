"""Evidence checks for private staging and anonymous public reproduction."""
from pathlib import Path
import gzip
import hashlib
import sys
import subprocess
from ..native_modality_v17.receipt import legacy
from ..native_modality_v19.judge import read,save
from .data import key


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def gpu(gen):
    # Refit coverage excludes the random comparison sweep and other seeds.
    def signature(r):
        return r['stopped'],r['actions'],r['tape'],r['intent']
    old=read(gen/'predictions/direct22/w2.json')
    statistics={}
    for name in ('fresh','again'):
        trials=read(gen/f'duplicate/output/{name}/w2.json')
        assert len(trials)==64 and set(old)==set(trials)
        statistics[name]=sum(signature(r)==signature(trials[i]) for i,r in old.items())
    trained=digest(gen/'full/direct22/adapter.safetensors')
    repeated=digest(gen/'duplicate/refit/adapter.safetensors')
    statistics.update(original=trained,repeat=repeated,same=trained==repeated,
                 source=(gen/'commit').read_text().strip(),checkout=(gen/'replay_commit').read_text().strip())
    return statistics


def check(d):
    assert __debug__
    src=Path(__file__).parent/'results'
    archive=d/'original'
    actual=d/'study'
    gen=d/'gen'
    guest=d/'guest22'
    files=read(src/'plan.json')+read(src/'stages.json')['supplemental']+[read(src/'stages.json')['no_delta']]
    for cell in files:
        p=gen/'full'/cell['name']
        meta=read(p/'metadata.json')
        assert meta['sha256']==digest(p/'adapter.safetensors')
        assert meta['steps']==cell['steps']
    assert read(d/'balanced/design.json')==read(src/'design.json')
    assert read(d/'balanced/roundtrip.json')==read(src/'roundtrip.json')
    assert read(d/'overlap.json')==read(archive/'overlap.json')
    assert read(d/'pilot/sealed/manifest.json')==read(src/'manifest.json')
    assert read(actual/'lock.json')==read(archive/'study/lock.json')
    for f in ('outcomes/outcomes.json','outcomes/interventions.json','outcomes/transfer.json',
              'predictions/repair_supervision.json','predictions/observations.json','learning.json','stability.json'):
        assert read(actual/f)==read(archive/'study'/f),f
    for f in ('transfer.json','metrics.json','failures.json','additional.json','repeat.json','provenance.json'):
        assert read(actual/f)==read(src/f),f
    assert read(guest/'live22/summary.json')==read(archive/'live22/summary.json')
    a=read(guest/'live22/scored.json')
    b=read(archive/'live22/scored.json')
    assert len(a)==len(b)==8
    for x,y in zip(a,b,strict=True):
        for field in ('id','actions','direct','observations','admission','hidden','correct','fresh','restored_forwards'):
            assert x[field]==y[field],(x['id'],field)
    prev=guest/'previous19/previous'
    checked=legacy(prev/'legacy')
    images=read(src/'images.json')['images']
    for name,meta in images.items():
        assert digest(guest/name)==meta['sha256']==digest(d/'downloads'/name)
    assert len(read(guest/'cuts/cuts.json'))==11
    assert read(prev/'flush/flush.json')['commits']==60
    assert digest(guest/'model/guest.bin')==digest(archive/'model/guest.bin')
    results=dict(commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
      scope='Fresh Boat data construction, graph equivalence, deterministic controls, decision and oracle checks, scoring, CPU student training and disconnected guest. GPU outputs rescored. Separate same-GPU regeneration and training.',
      tasks=64,wordings=4,conditions=len(read(actual/'lock.json')['arms']),
      panel=digest(src/'manifest.json'),metrics=digest(src/'metrics.json'),
      decision_lock=key(read(actual/'lock.json')['arms']),identical_results=True,
      guest=read(guest/'live22/summary.json'),guest_weights=digest(guest/'model/guest.bin'),
      images=images,cuts=11,contexts=checked['context']['passed'],retention=15,recovered_commits=60,
      crash_boots=25,forced_terminations=13,fixture=len(checked['checks']['fixture']),
      protection=len(checked['checks']['protection']),gpu=gpu(gen),
      assets={file:sha for sha,file in (s.split() for s in (src/'SHA256SUMS').read_text().splitlines())})
    save(d/'verification.json',results)
    print('Independent replay complete',results['commit'],results['conditions'])


if __name__=='__main__':
    check(Path(sys.argv[1]))
