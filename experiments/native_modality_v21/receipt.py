"""Clean-clone comparison with original research evidence."""
import gzip
import hashlib
from pathlib import Path
import subprocess
import sys

from ..native_modality_v17.receipt import legacy
from ..native_modality_v19.judge import read,save
from .evaluate import sha


def stream_digest(path):
    with gzip.open(path,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def sig(row):
    return row['stopped'],row['actions']


def repeated(d):
    origin=read(d/'request/wide-4000-21.json')
    checks={}
    for label,file in [('reload','wide-4000-21'),('repeat','repeat')]:
        rows=read(d/label/(file+'.json'))
        assert set(origin)==set(rows) and len(rows)==64
        same=all4=0
        for i in rows:
            a,b=origin[i],rows[i]
            assert len(a)==len(b)==4
            same+=int(sig(a[0])==sig(b[0]))
            all4+=int(list(map(sig,a))==list(map(sig,b)))
        checks[label]=dict(first=same,all_four=all4)
    checks['adapter']=sha(d/'full/wide-4000-21/adapter.safetensors')
    checks['retrained']=sha(d/'refit/repeat/adapter.safetensors')
    checks['identical_weights']=checks['adapter']==checks['retrained']
    checks['source']=(d/'repeat_commit').read_text().strip()
    return checks


def verify(d):
    assert __debug__
    source=Path(__file__).parent/'results'
    before=d/'original'
    original=read(before/'scores/scores.json')
    assert original==read(d/'scores/scores.json')
    fresh,prior=read(d/'study/metrics.json'),read(source/'metrics.json')
    for stats in (fresh,prior):
        for arm in ('free','guided'):
            del stats['summary']['guided'][arm]['wall']
    assert fresh==prior
    assert read(d/'study/failures.json')==read(source/'failures.json')
    assert read(d/'lock.json')==read(before/'lock.json')
    for folder in ('development-errors','observed'):
        for path in (before/folder).glob('*.json'):
            assert read(d/folder/path.name)==read(path),path
    assert read(d/'bank/growth.json')['milestones']==read(source/'growth.json')['milestones']
    fingerprint=stream_digest(d/'bank/experience.jsonl.gz')
    assert fingerprint==stream_digest(before/'bank/experience.jsonl.gz')
    for name,stats in read(d/'full/fits.json').items():
        assert sha(d/'full'/name/'adapter.safetensors')==stats['sha256']
    g=d/'g21'
    old=read(before/'live21/scored.json')
    for label,panel in read(g/'live21/scored.json').items():
        for a,b in zip(panel,old[label],strict=True):
            for x,y in zip(a,b,strict=True):
                for field in ('trials','direct','observations','admission','actions','rows','splice','hidden',
                              'correct','direct_correct','fresh','restored_forwards'):
                    assert x[field]==y[field],(field,x['id'])
    cases=read(g/'cuts/cuts.json')
    assert len(cases)==11
    prev=g/'previous19/previous'
    checked=legacy(prev/'legacy')
    assert read(prev/'flush/flush.json')['commits']==60
    images=read(source/'images.json')['images']
    for name,meta in images.items():
        assert sha(g/name)==sha(d/'downloads'/name)==meta['sha256']
    receipt=dict(commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
      scope='Fresh Boat CPU generation, search, hidden evaluation, guest fitting, inference and systems. Archived GPU predictions. Separate RunPod same-device repeat.',
      arms=len(original),tasks=len(read(d/'pilot/sealed/private.json')),decision_lock=sha(d/'lock.json'),
      identical_results=True,metrics=sha(source/'metrics.json'),panel=sha(source/'manifest.json'),
      corpus=read(d/'bank/growth.json')['milestones'],experience_sha256_uncompressed=fingerprint,
      guest=read(g/'live21/summary.json'),guest_weights=sha(g/'model/guest.bin'),images=images,
      cuts=len(cases),contexts=checked['context']['passed'],retention=15,recovered_commits=60,
      crash_boots=25,forced_terminations=13,fixture=len(checked['checks']['fixture']),
      protection=len(checked['checks']['protection']),gpu=repeated(d),
      assets={file:digest for digest,file in (s.split() for s in (source/'SHA256SUMS').read_text().splitlines())})
    save(d/'verification.json',receipt)
    print('Independent replay complete',receipt['commit'],receipt['arms'])


if __name__=='__main__':
    verify(Path(sys.argv[1]))
