"""Separate model-facing inputs and answer material on Boat."""
from pathlib import Path
import re
import sys
import tempfile
from ..native_modality_v17.corpus.build import engines
from ..native_modality_v19.judge import read,save
from .generate import verify,cases,program
from .ladder import encode,normalize
from .oracle import signature

EDITS=[
 ('operation','s + {n}','s * {n}','Use multiplication instead of adding the offset.'),
 ('constant','len(xs) - {n}','len(xs) - {m}','Increase the deduction by two.'),
 ('binding','{n} - s','{n} - len(xs)','Use the array size in place of saved state.'),
 ('invert','s < {n}','s > {n}','Reverse the strict comparison.'),
 ('conditional','s','s','If the saved state is below {n}, report the number of items instead.'),
 ('body','a + xs[i]','a - (xs[i] + i)','Instead subtract each reading plus its zero-based position.')]


def edits(vm):
    out=[]
    for j,(kind,old,new,delta) in enumerate(EDITS):
        for n in (2,5,8,11):
            def render(s,after):
                if kind=='body':
                    return program([f'a = {n}','for i in range(len(xs)):',f'    a = {s}','return a, s'])
                lines=[f'if s < {n}:','    return len(xs), s'] if kind=='conditional' and after else []
                return program(lines+[f'return {s}, s']).format(n=n,m=n+2)
            before=render(old,False)
            r=verify(vm,dict(id=f'edit-{j}-{n}',level=j,source=render(new,True)),cases())
            r['before']=encode(before)
            r['T5']=delta.format(n=n)
            r['T8']='Replace the installed program. '+r['prompt']
            assert signature(r['before'])!=signature(r['tape'])
            out.append(r)
    return out


def structured(r):
    return ' '.join(f'{name}:{kind}:{depth}({",".join(map(str,args))})' for name,kind,depth,args in r['ops'])


def project(folder):
    train=folder/'fit'
    train.mkdir()
    with tempfile.TemporaryDirectory() as work:
        save(folder/'edits.json',edits(engines(Path(work))[0]))
    for name in ('train','dev','test','fresh','history','edits'):
        rows=read(folder/f'{name}.json')
        if name in ('train','test','dev'):
            for r in rows:
                r['structured']=structured(r)
        if name=='train':
            save(train/'records.json',[{k:r[k] for k in ('id','source','normal','tape','ops','prefix',
                'actions','spec','words','prompt','structured')} for r in rows])
            save(train/'broad.json',[r['id'] for r in rows])
        elif name=='dev':
            save(train/'dev.json',[dict(id=r['id'],source=r['source'],prompt=r['prompt']) for r in rows])
        elif name=='edits':
            save(folder/'change.json',[{k:r[k] for k in ('id','before','T5','T8')} for r in rows])
        else:
            save(folder/f'public-{name}.json',[dict(id=r['id'],prompt=r['prompt']) for r in rows])
            save(folder/f'source-{name}.json',[dict(id=r['id'],source=r['source']) for r in rows])
            if name=='test':
                for r in rows:
                    r['variant']=re.sub(r'\b(xs|s|a|b|c|i|j)\b',lambda m:'old_'+m[0],r['source'])
                    assert normalize(r['variant'])==r['normal']
                save(folder/'guided.json',[{k:r[k] for k in ('id','tape','normal','variant','prefix',
                    'source','structured')} for r in rows])


if __name__=='__main__':
    project(Path(sys.argv[1]))
