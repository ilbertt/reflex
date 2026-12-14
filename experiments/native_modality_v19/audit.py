"""Independent G19 evidence checks. Input directories must be isolated."""
from pathlib import Path
import gzip
import hashlib
import json
import re
import sys
import tarfile


def digest(path):
    with open(path,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def check_archive(archive):
    # Reject device files, path escapes, links, private environment data and credentials.
    sensitive = re.compile(rb'-----BEGIN [A-Z ]*PRIVATE KEY|gh[pousr]_[A-Za-z0-9_]{20,}|'
                           rb'hf_[A-Za-z0-9]{20,}|AKIA[A-Z0-9]{16}|Bearer [A-Za-z0-9]{18,}|'
                           rb'/Users/|/home/user/|/root/|bx_[a-z0-9]{8}')
    with tarfile.open(archive,'r:gz') as f:
        members = f.getmembers()
        assert len({m.name for m in members}) == len(members)
        for m in members:
            path=Path(m.name)
            assert not path.is_absolute() and '..' not in path.parts, path
            assert m.isdir() or m.isfile(), path
            if m.isfile() and path.suffix in ('.json','.gz','.txt','.log','.jsonl'):
                b=f.extractfile(m).read()
                if path.suffix=='.gz':
                    b=gzip.decompress(b)
                assert not sensitive.search(b),path
    print(archive.name,len(members),digest(archive))


def check_fresh(saved, fresh, arm='combined-19', retrained=False):
    # No timing or stochastic proposals are considered evidence of greedy agreement.
    path=Path(arm)/'predictions.json'
    a,b=(read(folder/path) for folder in (saved,fresh))
    assert len(a)==len(b)==56
    before=digest(saved/arm/'adapter.safetensors')
    meta=read(fresh/arm/'metrics.json')
    assert meta['steps']==(400 if retrained else 0)
    if retrained:
        assert digest(fresh/arm/'adapter.safetensors')==meta['adapter_sha256']
    else:
        assert meta['reloaded'] and before==meta['adapter_sha256']
    def signature(r):
        return r['stopped'],r['actions']
    exact,greedy,delta=0,0,[]
    for r,s in zip(a,b,strict=True):
        assert r['id']==s['id']
        u,v=[list(map(signature,row['candidates'])) for row in (r,s)]
        if u[0]!=v[0]:
            delta.append(r['id'])
        greedy += u[0]==v[0]
        exact += u==v
    return dict(records=len(a),greedy=greedy,all_candidates=exact,changed=delta,
                sha256=before,repeat_sha256=meta['adapter_sha256'],
                steps=meta['steps'],same_adapter=before==meta['adapter_sha256'])


if __name__=='__main__':
    for arg in sys.argv[1:]:
        check_archive(Path(arg))
