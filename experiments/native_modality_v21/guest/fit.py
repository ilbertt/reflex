"""Boat CPU resident policy. Export numerical weights and verified action memory."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import struct
import sys

import numpy as np

from ...native_modality_v20.guest.fit import features, WIDTH, BINS

LIMIT, CLASSES, BANK, STEPS, SEED = 96, 32, 1024, 600, 2101
STOP = (0,0,0,0)


def rows(task):
    return [tuple(a[:4]) for a in task['actions']]


def fit(source,out):
    out.mkdir(parents=True,exist_ok=True)
    records = json.loads(source.read_bytes())
    assert records and all(r.get('split','train')=='train' for r in records)
    # Only the functions accepted by lower19 can be emitted by this student.
    records = [r for r in records if 0<len(r['actions'])<=LIMIT and
               all(a[0] not in (16,17,19) and not any(a[4:]) for a in r['actions'])]
    assert records
    rng = np.random.default_rng(SEED)
    pick = rng.permutation(len(records))[:4096]
    train = [records[i] for i in pick]
    # Mix small and long programs. Keep the table free of language strings.
    shortest = sorted(range(len(train)),key=lambda i:len(train[i]['actions']))
    ids = list(dict.fromkeys(shortest[:BANK//4]+list(range(len(train)))))[:BANK]
    memory = np.zeros((BANK,LIMIT,4),dtype='<i4')
    for j,i in enumerate(ids):
        g = rows(train[i])
        memory[j,:len(g)] = g
    raw = np.stack([features(t['request']) for t in train]).astype(np.float32)
    scale = ((raw>0).sum(axis=0)+1.)**-.5 * (raw.sum(axis=0)>0)
    x = raw * scale.astype(np.float32)
    x /= np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-8)
    seen = scale>0
    x = x[:,seen]
    # Each position has elementary one-row symbols and an explicit end.
    # No labels for unrepresented rows and no substitute gold token.
    freq = [Counter() for _ in range(LIMIT+1)]
    for t in train:
        for j,row in enumerate(rows(t)):
            freq[j][row] += 1
    dictionary = np.zeros((LIMIT+1,CLASSES,4),dtype='<i4')
    index=[]
    for j,c in enumerate(freq):
        index.append({STOP:0})
        for k,(row,_) in enumerate(c.most_common(CLASSES-1),1):
            dictionary[j,k]=row
            index[j][row]=k
    target = np.full((len(x),LIMIT+1),-1,dtype=int)
    missing=0
    for i,t in enumerate(train):
        for j,row in enumerate(rows(t)+[STOP]):
            target[i,j]=index[j].get(row,-1)
            missing+=int(target[i,j]<0)
    def init(i,j):
        return rng.normal(0,.09,(i,j)).astype(np.float32)
    params=[init(x.shape[1],WIDTH),np.zeros(WIDTH,np.float32),
            init((LIMIT+1)*CLASSES,WIDTH),np.zeros((LIMIT+1)*CLASSES,np.float32)]
    w,b,u,c=params
    m,v=[[np.zeros_like(p) for p in params] for _ in range(2)]
    hist=[]
    for step in range(1,STEPS+1):
        batch=rng.integers(len(x),size=64)
        z=np.maximum(0,x[batch]@w+b)
        logits=(z@u.T+c).reshape(len(batch),LIMIT+1,CLASSES)
        y=target[batch]
        sample,pos=np.where(y>=0)
        if step==1 or step%100==0:
            hist.append([step,int((logits.argmax(axis=2)==y).sum()),len(sample)])
        logits-=logits.max(axis=2,keepdims=True)
        np.exp(logits,out=logits)
        logits/=logits.sum(axis=2,keepdims=True)
        logits[y<0]=0
        logits[sample,pos,y[sample,pos]]-=1
        err=logits.reshape(len(batch),-1)/len(sample)
        dz=(err@u)*(z>0)
        for p,g,a,h in zip(params,[x[batch].T@dz,dz.sum(0),err.T@z,err.sum(0)],m,v):
            a*=.9
            a+=.1*g
            h*=.999
            h+=.001*g*g
            p-=.01*(a/(1-.9**step))/(np.sqrt(h/(1-.999**step))+1e-8)
    full=np.zeros((BINS,WIDTH),np.float32)
    full[seen]=w
    blob=struct.pack('<4sIII',b'R21S',1,WIDTH,len(ids))
    blob+=b''.join(t.astype('<f4').tobytes() for t in [scale,full,b,u,c])
    blob+=dictionary.tobytes()+memory.tobytes()
    (out/'guest.bin').write_bytes(blob)
    (out/'fit.json').write_text(json.dumps(dict(steps=STEPS,seed=SEED,
        minibatch_field_matches=hist,train=len(train),memory=[train[i]['id'] for i in ids],
        unsupervised_rows=missing,bytes=len(blob),sha256=hashlib.sha256(blob).hexdigest(),
        training_sha256=hashlib.sha256(source.read_bytes()).hexdigest()),
        sort_keys=True,indent=2)+'\n')
    print('student21',len(train),len(ids),hist[-1],len(blob))


if __name__=='__main__':
    fit(*map(Path,sys.argv[1:]))
