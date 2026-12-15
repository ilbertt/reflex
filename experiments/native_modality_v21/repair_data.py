"""Collect failed development episodes from the already fitted matched cells."""
from collections import Counter
from pathlib import Path
import sys
from ..native_modality_v19.judge import read,save
from .corpus import key
from .feedback import collect


def gather(root):
    tasks=read(root/'bank/dev.json')
    seen=set()
    output=[]
    episodes=[]
    sources=Counter()
    out=root/'more_errors'
    out.mkdir()
    for cell in ('wide-4000','narrow-4000'):
        for seed in (21,31,41):
            name=f'{cell}-{seed}'
            folder=out/name
            if name=='wide-4000-21':
                folder=root/'development-errors'
            else:
                collect(tasks,read(root/f'full/{name}/development.json'),folder,True)
            traces=read(folder/'traces.json')
            for r in read(folder/'errors.json'):
                i=r['id']
                failure=traces[i]
                digest=key([i,failure['start']['actions'],failure['start']['stopped']])
                if digest in seen:
                    continue
                seen.add(digest)
                episodes.append(dict(source=name,id=i,multi=failure['multi'],rebuild=failure['rebuild'],
                                      digest=digest))
                output.append(r)
                sources[name]+=1
    save(out/'errors.json',output)
    save(out/'index.json',episodes)
    print('unique development failures',len(output),sources)
    for mode in (True,False):
        group=[r for r in episodes if r['multi']==mode]
        print('multi',mode,len(group),'unique tasks',len({r['id'] for r in group}))


if __name__=='__main__':
    gather(Path(sys.argv[1]))
