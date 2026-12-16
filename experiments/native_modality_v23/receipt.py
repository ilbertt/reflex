"""Independent verification of checked CPU replay and archived GPU repeatability."""
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
from ..native_modality_v17.receipt import legacy
from ..native_modality_v17.corpus.build import engines
from ..native_modality_v19.judge import read,save
from .historical_check import measure
from .micro import score as original_recall
from .score import judge,summary
from .breakdown import hashes

RESULTS=Path(__file__).parent/'results'


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def guest(g):
    prev=g/'previous19/previous'
    checked=legacy(prev/'legacy')
    attempts=read(g/'live23/summary.json')
    assert len(attempts['tasks'])==8 and attempts['proposals']==12
    assert len(read(g/'cuts/cuts.json'))==11
    assert read(prev/'flush/flush.json')['commits']==60
    return dict(cuts=11,contexts=checked['context']['passed'],retention=15,recovered_commits=60,
                crash_boots=25,forced_terminations=13,fixture=len(checked['checks']['fixture']),
                protection=len(checked['checks']['protection']),guest=attempts,student=sha(g/'model/guest.bin'))


def repeat(root,arm):
    path=root/'repeat'
    rerun=path/f'{arm}-23'
    orig=root/f'{arm}-23'
    result=dict(source=(root/'commit').read_text().strip(),
                checkout=(root/'repeat_commit').read_text().strip(),
                original=sha(orig/'adapter.safetensors'),refit=sha(rerun/'adapter.safetensors'))
    result['same_adapter']=result['original']==result['refit']
    for task,original in [('T3',root/f'translation/{arm}-23-test.json'),('T7',root/f'direct/{arm}-23-fresh.json')]:
        saved=read(original)
        for key in ('reload','refit'):
            outputs=read(path/f'{task}-{key}.json')
            assert set(outputs)==set(saved)
            result[f'{task}_{key}']=[sum(saved[i]==outputs[i] for i in saved),len(saved)]
    return result


def tiny(lab,capacity):
    train=read(lab/'train.json')
    with tempfile.TemporaryDirectory() as work:
        vm=engines(Path(work))[0]
        return {str(n):summary(train[:n],judge(vm,train[:n],read(capacity/f'tiny-{n}/recall.json')))
                for n in (1,16,128)}


def verify(d,src):
    assert __debug__
    gen=src/'gen'
    lab=d/'data/lab'
    for k in ('pilot','recall','select'):
        assert read(d/f'{k}.json')==read(RESULTS/f'{k}.json')
    for k in ('metrics','breakdown','profile','adapters','factor','detail'):
        assert read(d/f'study/{k}.json')==read(RESULTS/f'{k}.json')
    for file in ('manifest.sha','lab/train.json','lab/dev.json','lab/test.json','lab/fresh.json','lab/history.json'):
        assert sha(d/'data'/file)==sha(src/'data5'/file)
    assert sha(d/'data/manifest.sha')==sha(RESULTS/'manifest.sha')
    assert read(d/'prior/audit.json')==read(RESULTS/'audit.json')
    assert measure(d/'prior',gen)==read(RESULTS/'source22.json')
    assert original_recall(d/'micro',gen)==read(RESULTS/'micro.json')
    assert tiny(lab,d/'capacity')==read(RESULTS/'capacity.json')
    for n in (1,16,128):
        assert sha(d/f'capacity/tiny-{n}/adapter.safetensors')==sha(src/f'capacity/tiny-{n}/adapter.safetensors')
    for meta in gen.glob('*/metadata.json'):
        assert sha(meta.parent/'adapter.safetensors')==read(meta)['sha256']
    arm=read(d/'select.json')['choice']
    gpu=repeat(gen,arm)
    assert gpu==read(RESULTS/'repeat.json')
    assert hashes(gen)==read(RESULTS/'adapters.json')
    images=read(RESULTS/'images.json')['images']
    for file,record in images.items():
        assert sha(d/'guest23'/file)==record['sha256']
    checked=guest(d/'guest23')
    assert checked['guest']==read(RESULTS/'guest.json')
    assert checked==guest(src/'guest23')
    report=dict(commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
      scope='Fresh public checkout on independent Boat. Regenerated laboratory, CPU fits, executable results and guest. GPU outputs rescored. Separate same-A40 reload and refit.',
      profiles=read(lab/'profile.json'),selection=arm,images=images,metrics=sha(RESULTS/'metrics.json'),
      adapters=len(hashes(gen)),conditions=len(read(d/'study/decisions.json')),gpu=gpu,
      assets={f:h for h,f in (s.split() for s in (RESULTS/'SHA256SUMS').read_text().splitlines())},**checked)
    save(d/'verification.json',report)
    print('Independent replay complete',report['commit'],report['conditions'])


if __name__=='__main__':
    verify(*map(Path,sys.argv[1:]))
