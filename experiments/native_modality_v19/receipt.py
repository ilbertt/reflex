"""Verify independent replay against the pinned record without normalizing away failures."""
import subprocess
from pathlib import Path
import sys

from .audit import read, digest
from .judge import save
from .metrics import summarize, ROOT


def verify(work):
    commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    guest=work/'guest19'
    outputs=work/'data'
    reference=work/'original'
    result=work/'analysis'
    summarize(outputs,guest,result)
    stats=read(result/'metrics.json')
    assert read(outputs/'scores/stable.json')==read(reference/'scores/stable.json')
    assert read(result/'prefix.json')==read(ROOT/'results/prefix.json')
    assert digest(outputs/'devices.json')==digest(reference/'devices.json')
    freeze=read(ROOT/'results/guest-freeze.json')
    demo=read(guest/'live/guest-demo.json')
    demo0=read(reference/'live/guest-demo.json')
    for section in ('panel','control'):
        for old,new in zip(demo0[section],demo[section],strict=True):
            for field in ('goal','prompt','actions','rows','installed','pointer_receipts','changes',
                          'correction','correct','hidden','admission','restored_forwards','post_boot'):
                assert new.get(field)==old.get(field), (new['goal'],field)
    old=read(ROOT/'results/metrics.json')
    for name in ('arms','pilot_exact','stock_unchanged','fresh','refit','device','repair','primary_paired'):
        assert stats[name]==old[name],name
    for name,groups in stats['programs'].items():
        for cohort in ('all','A','B','C','D','E'):
            for field in ('first','chosen','wrong','abstain','any_of_four','solved'):
                assert groups[cohort][field]==old['programs'][name][cohort][field]
    image=read(ROOT/'results/images.json')
    for name,meta in image['images'].items():
        assert digest(guest/name)==meta['sha256']==digest(work/name)
    receipt=dict(commit=commit,scope='Anonymous public clone on Boat. Deterministic corpus, compiled execution, archived GPU rescoring and fresh disconnected guest inference.',
                 separate_runpod_replay=stats['fresh'],runpod_source=(outputs/'fresh/commit').read_text().strip(),
                 selected_training_repeat=stats['refit'],full_sweep_retrained=False,artifacts={},images=image['images'],
                 corpus=read(outputs/'freeze.json'),case_checks=read(outputs/'verification.json'),
                 stable_scores=digest(outputs/'scores/stable.json'),guest=stats['guest'],device=stats['device'],
                 contexts=30,fixture=129,production=57,retained_cuts=15,legacy_crash_boots=25,
                 recovered_media_commits=60,student=freeze['sha256'])
    for line in (ROOT/'results/SHA256SUMS').read_text().splitlines():
        sha,name=line.split()
        assert digest(work/name)==sha
        receipt['artifacts'][name]=sha
    save(work/'verification.json',receipt)
    print('Independent replay complete',commit)


if __name__=='__main__':
    verify(Path(sys.argv[1]))
