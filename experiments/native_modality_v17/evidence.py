"""Audit and package only the bounded synthetic study and guest outputs."""
import argparse
import gzip
import json
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tarfile
from .receipt import collect,digest,read
from experiments.native_modality_v15.publish import encode


def archive(root,paths,target):
    files={}
    with tarfile.open(target,'w:gz') as tar:
        for path in sorted(paths):
            assert not path.is_symlink() and path.is_file(),path
            if path.suffix in ('.gz','.json','.log'):
                b=gzip.open(path).read() if path.suffix=='.gz' else path.read_bytes()
                if re.search(rb'gh[pousr]_[A-Za-z0-9]{20,}|PRIVATE KEY|hf_[a-zA-Z0-9]{20,}|rpa_[a-zA-Z0-9]{16,}|/Users/|Authorization:|/root/|/home/user/|Bearer |AWS_SECRET|password=',b,re.I):
                    raise ValueError(f'export scan failed for {path.name}')
            else:
                assert path.suffix in ('.bin','.npy','.ppm','.raw','.safetensors'),path
            key=str(path.relative_to(root))
            assert key not in files
            files[key]=digest(path)
            item=tarfile.TarInfo(key)
            item.size=path.stat().st_size
            with path.open('rb') as f:tar.addfile(item,f)
    return files


def verify_model_files(root):
    models=root/'models'
    reports={}
    for path in sorted(models.glob('*/metrics.json')):
        m=read(path)
        key=path.parent.name
        if 'adapter_sha256' in m:
            adapter=path.with_name('adapter.safetensors')
            assert digest(adapter)==m['adapter_sha256']
            if m['lora_parameters']:
                assert any(v>0 for k,v in m['gradient_rows'].items() if k.endswith('.right'))
        if m['arm'] not in ('text','unadapted'):
            assert m['lm_head_calls']==m['text_decodes']==m['generate_calls']==0
        reports[key]={k:v for k,v in m.items() if k not in ('gradient_rows','train','evaluation')}
    assert len(reports)==17 and reports['small-17-pilot']['gate_pass']
    actual=(root/'example.bin').read_bytes()
    assert len(actual)==1540
    n=struct.unpack_from('<i',actual)[0]
    assert 1<=n<=40
    replay=[list(struct.unpack_from('<4i',actual,4+16*i)) for i in range(n)]
    assert replay==read(models/'small-17-pilot/predictions.json')[0]['free'][0]
    return reports


def make(root,out):
    out.mkdir(exist_ok=True,parents=True)
    observed=collect(root)
    def load(name):return read(root/(name+'.json'))
    data=dict(corpus=observed['corpus'],prior=observed['prior'],training=verify_model_files(root),
        scores=observed['scores']['summary'],repair=load('repair/repair'),devices=load('devices/devices'),
        guest=load('guest/guest-check'),guest_training=load('models/guest/fit'),images=load('images'),
        layout=load('layout'),workflows=load('live/guest-demo'),safety=load('live/guest-safety'),
        illustration=load('illustration/illustration'),legacy=dict(
            checks={k:len(v) for k,v in observed['legacy']['checks'].items()},
            disk_boots=len(observed['legacy']['crash']['boots']),context=load('legacy/context')['passed'],
            forced_terminations=load('legacy/crash/crash')['forced_terminations'],
            v15={k:v['correct'] for k,v in observed['legacy']['v15']['metrics']['arms'].items()}))
    def save(name,obj):
        (out/name).write_text(json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+'\n')
    save('metrics.json',data)
    for name in ('primary','alternate','seen','illustration'):
        path=root/'illustration' if name=='illustration' else root/'live'/name
        encode(path/'frames',out/(name+'.mp4'))
        src=sorted(path.glob('*.ppm'))[-1]
        subprocess.run(['ffmpeg','-v','error','-y','-i',src,out/(name+'.png')],check=True)
        shutil.copyfile(path/'disk.raw',out/(name+'.raw'))
    shutil.copyfile(root/'models/guest/guest.bin',out/'guest.bin')
    paths=[]
    selected=['data','models','prior.json','layout.json','images.json','scores','repair','devices',
        'guest','live','illustration','example.bin','legacy/fixture.json','legacy/protection.json',
        'legacy/safety.json','legacy/context.json','legacy/schedule','legacy/crash','legacy/demo',
        'legacy/legacy','legacy/firmware.json','legacy/firmware.ppm']
    for name in selected:
        path=root/name
        assert path.exists(),path
        paths.extend(f for f in path.rglob('*') if f.is_file()) if path.is_dir() else paths.append(path)
    files=archive(root,[p for p in paths if p.suffix!='.safetensors'],out/'native-modality-v17-evidence.tar.gz')
    adapters=archive(root,[p for p in paths if p.suffix=='.safetensors'],out/'reflex-v17-adapters.tar.gz')
    assert len(adapters)==15
    save('files.json',dict(evidence=files,adapters=adapters))
    for k in ('images.json','reflex-v17-images.tar.gz','reflex-v17-mechanism.elf'):
        shutil.copyfile(root/k,out/k)
    hashes={f.name:digest(f) for f in out.iterdir() if f.name!='SHA256SUMS'}
    for k,v in observed['images']['images'].items():hashes[k]=v['sha256']
    (out/'SHA256SUMS').write_text(''.join(f'{v}  {k}\n' for k,v in sorted(hashes.items())))
    print(len(files),'evidence files and',len(adapters),'adapters')


def verify(root,which):
    files=read(Path(__file__).parent/'results/files.json')[which]
    for key,h in files.items():
        if digest(root/key)!=h:raise ValueError(key)
    print('Verified',len(files),which,'files')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('out',type=Path,nargs='?')
    parser.add_argument('--verify',choices=('adapters','evidence'))
    opt=parser.parse_args()
    if opt.verify:verify(opt.root,opt.verify)
    else:make(opt.root,opt.out)
