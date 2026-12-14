"""Create the release from a tested Boat output tree and frozen RunPod features."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import tarfile

from experiments.native_modality_v15.publish import encode

def digest(f):
    with f.open('rb') as src:return hashlib.file_digest(src,'sha256').hexdigest()

def stats(base,features):
    def load(name):return json.loads((base/(name+'.json')).read_text())
    summary={k:load(k) for k in ['images','abi','oracle','context','safety','firmware','layout']}
    for k in ['protection','fixture']:
        checks=load(k)['checks']
        assert all(x['passed'] for x in checks)
        summary[k]=len(checks)
    summary['native']=load('native/native')
    summary['legacy']={k:{field:v[field] for field in ('correct','wrong','abstain')} for k,v in load('legacy/study/metrics')['arms'].items()}
    summary['gpu']={}
    for m in ['small','coder']:
        run=json.loads((features/m/'run.json').read_text())
        record=load(m+'-score')
        assert run['redacted']==0
        record['run']={k:run[k] for k in ('model','revision','dtype','peak_allocated_bytes','generated_tokens','device','feature_shape','torch','transformers','cuda','batch','download_load_seconds')}
        for mode in ('features','diagnostic'):
            record[mode+'_ms']=sum(x['elapsed_ms'] for x in run['batches'] if x['kind']==mode)
        summary['gpu'][m]=record
    summary['disk']=load('crash/crash')
    summary['schedule']=load('schedule/schedule')
    summary['demo']=load('demo/demo')
    summary['storage_tests']=[(base/(name+'-test.log')).read_text().strip() for name in ('store','barriers')]
    rows=summary['disk']['boots']
    summary['disk']['median_boot_ms']=statistics.median(r['boot_ms'] for r in rows)
    summary['disk']['median_recovery_ms']=statistics.median(r['recovery_ms'] for r in rows)
    summary['disk']['median_write_ms']=statistics.median(summary['disk']['commits_ms'])
    return summary

def pack(base,features,out):
    out.mkdir(parents=True,exist_ok=True)
    data=stats(base,features)
    archive=out/'native-modality-v16-evidence.tar.gz'
    paths=['oracle.json','images.json','abi.json','layout.json','safety.json','firmware.json',
           'fixture.json','protection.json','small-score.json','coder-score.json','context.json',
           'store-test.log','barriers-test.log','native','demo','schedule','crash','legacy','firmware.ppm']
    # Select exclusively self-generated synthetic research files.
    selected={}
    for root,names in ((base,paths),(features,['small','coder'])):
        for name in names:
            path=root/name
            assert path.exists()
            for f in (sorted(path.rglob('*')) if path.is_dir() else [path]):
                if f.is_dir():continue
                assert not f.is_symlink() and f.suffix in ('.gz','.json','.ppm','.raw','.log','.bin','.npy'),f
                if f.suffix not in ('.ppm','.npy'):
                    b=gzip.open(f).read() if f.suffix=='.gz' else f.read_bytes()
                    if re.search(rb'gh[pousr]_[A-Za-z0-9]{20,}|PRIVATE KEY|hf_[a-zA-Z0-9]{20,}|rpa_[a-zA-Z0-9]{16,}|/Users/|Authorization:|/root/|/home/user/|Bearer |AWS_SECRET|password=',b,re.I):
                        raise ValueError(f'export scan failed for {f.name}')
                selected[str(f.relative_to(root))]=f
    manifest={name:digest(f) for name,f in selected.items()}
    with tarfile.open(archive,'w:gz') as tar:
        for name,f in selected.items():
            item=tarfile.TarInfo(name)
            item.size=f.stat().st_size
            with f.open('rb') as stream:tar.addfile(item,stream)
    (out/'files.json').write_text(json.dumps(manifest,sort_keys=True,indent=2)+'\n')
    assert encode(base/'demo/frames',out/'workspace.mp4')==data['demo']['frame_count']
    for frame in sorted((base/'demo').glob('*.ppm'))+[base/'firmware.ppm']:
        subprocess.run(['ffmpeg','-v','error','-y','-i',frame,out/(frame.stem+'.png')],check=True)
    shutil.copyfile(base/'demo/disk.raw',out/'workspace.raw')
    for f in ['reflex-v16-images.tar.gz','reflex-v16-mechanism.elf','images.json']:
        shutil.copyfile(base/f,out/f)
    (out/'metrics.json').write_text(json.dumps(data,sort_keys=True,indent=2)+'\n')
    hashes={p.name:digest(p) for p in out.iterdir() if p.name!='SHA256SUMS'}
    for k,v in data['images']['images'].items():
        assert digest(base/k)==v['sha256']
        hashes[k]=v['sha256']
    (out/'SHA256SUMS').write_text(''.join(f'{v}  {k}\n' for k,v in sorted(hashes.items())))
    print(len(manifest),'evidence files',archive.stat().st_size,'archived bytes')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for arg in ('base','features','out'):p.add_argument(arg,type=Path)
    pack(**vars(p.parse_args()))
