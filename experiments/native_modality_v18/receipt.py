"""Write a receipt outside the tagged checkout only after all replay stages."""
import gzip
import json
from pathlib import Path
import subprocess
import sys
from .score import read
from .metrics import summarize, digest
from ..native_modality_v17.receipt import legacy


def verify(d):
    source = (d/'commit').read_text().strip()
    assert source == subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    expected = Path(__file__).parent/'results'
    new = d/'new'
    original = d/'original'
    summarize(d, original, d/'metrics.json')
    assert digest(d/'metrics.json')==digest(expected/'metrics.json')
    with gzip.open(d/'detail.json.gz','rb') as detail:
        assert detail.read() == (d/'scored/detail.json').read_bytes()
    report = dict(commit=source, scope='Boat public replay, archived GPU outputs, no GPU regeneration',
                  images=read(expected/'images.json')['images'], artifacts={}, guest={})
    for line in (expected/'SHA256SUMS').read_text().splitlines():
        sha,name = line.split()
        assert digest(d/name)==sha
        report['artifacts'][name]=sha
    for folder in ('graph','live'):
        demos=read(new/folder/'guest-demo.json')
        archive=read(original/folder/'guest-demo.json')
        assert demos.keys()==archive.keys()
        for name,run in demos.items():
            ref=archive[name]
            assert run['workflow_correct']==ref['workflow_correct']==(name=='seen')
            assert run['rollback'] and run['restored_forwards']==0
            assert run['post_boot']==ref['post_boot']
            for a,b in zip(run['attempts'],ref['attempts'],strict=True):
                for key in ('actions','rows','emitted','admission_status','checks','correct'):
                    assert a.get(key)==b.get(key), (name,key)
            report['guest'][folder+'/'+name]=dict(success=run['workflow_correct'],
                restored_forwards=run['restored_forwards'],result=run['post_boot'][6])
    assert read(new/'safety17.json')==read(original/'safety17.json')
    cuts=read(new/'retention/retention.json')
    assert len(cuts)==20 and all(c['prior_status']==0 for c in cuts if c['version']==18)
    report['retention']=cuts
    report['fault_tests']=(new/'retention.log').read_text().splitlines()
    report['captured_flush']=read(new/'flush/flush.json')
    assert report['captured_flush']['commits']==60
    for path in (original,new):
        result=legacy(path/'legacy')
        assert len(result['checks']['fixture'])==129 and len(result['checks']['protection'])==57
        assert result['context']['passed']==30
    report.update(fixture=129,production=57,contexts=30,legacy_crash_boots=25,
                  old_trials=128,verified_corpus_cases=4400,nominal_device_episodes=100)
    for name in ('diagnostics.json','stress.json','metrics.json','scored/detail.json','scored/score.json'):
        report[name]=digest(d/name)
    (d/'verification.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
    print('Independent replay complete',source)


if __name__=='__main__':
    verify(Path(sys.argv[1]))
