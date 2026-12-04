"""Numerical program projections over a frozen language representation."""
import struct
import numpy as np
from .corpus import X,Y,ACC,LAST,IMM,ADD,SUB,MUL,LT,EQ,SELECT,CALL

STOP=0
DECLINE=13
ZERO=14
POINTER=32
NEG_POINTER=96
SLOTS=17
RANDOM_WIDTH=128
SEEDS=(42,91,137)
ARMS=("foundation","compact","distilled")


def integers(objects):
    return [int(o[1]) for o in objects if o[0]==1 and o[2]>=0]


def tape(rows,objs):
    values=integers(objs)
    result=[]
    for op,a,b,c in rows:
        if op==IMM:
            if a==0: result.append(ZERO)
            elif a in values: result.append(POINTER+values.index(a))
            else: result.append(NEG_POINTER+values.index(-a))
        else:
            result.append(op)
    return (result or [DECLINE])+[STOP]*(SLOTS-max(len(rows),1))


def lower(symbols,objs):
    values=integers(objs)
    stack=[];rows=[]
    for sym in symbols:
        if sym==STOP:
            return rows if len(stack)==1 else None
        if sym==DECLINE:return [] if not rows else None
        if len(rows)>=16:return None
        if sym in (X,Y,ACC,LAST):row=[sym,0,0,0]
        elif sym==ZERO or sym>=POINTER:
            idx=sym-(NEG_POINTER if sym>=NEG_POINTER else POINTER)
            if sym!=ZERO and idx>=len(values):return None
            val=0 if sym==ZERO else values[idx]*(-1 if sym>=NEG_POINTER else 1)
            if not -2147483648<=val<=2147483647:return None
            row=[IMM,val,0,0]
        elif sym in (ADD,SUB,MUL,LT,EQ,SELECT,CALL):
            n=3 if sym==SELECT else 2
            if len(stack)<n:return None
            args=stack[-n:];del stack[-n:]
            row=[sym,0,*args] if sym==CALL else [sym,*args,*([0]*(3-n))]
        else:return None
        stack.append(len(rows));rows.append(row)
    return rows if len(stack)==1 and len(rows)<=16 else None


def qpool(states):
    cols=(2*np.arange(96)+1)*states.shape[1]//192
    s=states[:,cols].astype(np.float32)
    s=s/(1+np.abs(s))
    return np.concatenate([s[-1],s.mean(0),s.max(0)])


def design(x,projection):
    x=np.atleast_2d(x).astype('f')
    latent=np.maximum(0.,x@projection)
    latent/=np.linalg.norm(latent,axis=1,keepdims=True).clip(min=1e-8)
    return np.c_[x,.4*latent,np.ones(len(x),dtype='f')]


def fit(features,targets,seed):
    random=np.random.default_rng(seed).standard_normal((features.shape[1],RANDOM_WIDTH),dtype='f')
    z=design(features,random)
    y=np.asarray(targets)
    classes=[sorted({int(a) for a in col}) for col in y.T]
    one_hot=np.concatenate([y[:,i,None]==opts for i,opts in enumerate(classes) if len(opts)>1],1)
    # Use double precision for the normal-equation solve; inference tensors use FP32.
    gram=z.astype('d')@z.astype('d').T+np.eye(len(z))*.02
    coef=(z.astype('d').T@np.linalg.solve(gram,one_hot.astype('d'))).astype('f')
    return {"random":random,"coef":coef},classes


def decode(feature,weights,classes,objects):
    logits=(design(feature,weights['random'])@weights['coef'])[0]
    offset=0;tokens=[];margin=1e20
    for opts in classes:
        n=len(opts)
        if n>1:
            block=logits[offset:offset+n]
            j=int(block.argmax())
            margin=min(margin,float(block[j]-np.partition(block,-2)[-2]))
            offset+=n
        else:j=0
        sym=opts[j];tokens.append(sym)
        if sym in (STOP,DECLINE):break
    rows=lower(tokens,objects)
    return dict(rows=rows,confidence=float(margin) if rows is not None else -1.0,
                tokens=tokens,valid=rows is not None)


def binary(weights,classes):
    p=weights["random"].astype("<f4")
    w=weights["coef"].astype("<f4")
    vocab=sum(classes,[])
    header=struct.pack("<6i",0x57313052,p.shape[0],p.shape[1],len(classes),len(vocab),w.shape[1])
    return header+np.array(list(map(len,classes)),"<i4").tobytes()+np.array(vocab,"<i4").tobytes()+p.tobytes()+w.tobytes()
