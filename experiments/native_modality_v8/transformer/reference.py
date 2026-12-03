"""Independent, batched NumPy reference for the published TinyStories causal decoder."""
import struct
import numpy as np


class Tokenizer:
    def __init__(self,path):
        data=path.read_bytes()
        pos=4
        self.vocab=[]
        self.scores=[]
        for _ in range(512):
            score,size=struct.unpack_from("<fi",data,pos)
            self.vocab.append(data[pos+8:pos+8+size])
            self.scores.append(score)
            pos+=8+size
        assert pos==len(data)
        self.ids={v:i for i,v in enumerate(self.vocab)}
        self.merge={}
        for i,token in enumerate(self.vocab):
            for split in range(1,len(token)):
                a,b=token[:split],token[split:]
                if a in self.ids and b in self.ids:
                    self.merge[self.ids[a],self.ids[b]]=i

    def encode(self,text):
        data=text.encode("ascii")
        ids=[1]
        if data:
            ids.append(self.ids[b" "])
        ids.extend(self.ids.get(bytes([b]),b+3) for b in data)
        while True:
            choices=[(self.scores[k],-i,k) for i,(a,b) in enumerate(zip(ids,ids[1:]))
                     if (k:=self.merge.get((a,b))) is not None]
            if not choices: return ids
            _,offset,k=max(choices)
            i=-offset
            ids[i:i+2]=[k]


def norm(x,scale):
    return x*(1/np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+np.float32(1e-5)))*scale


class Decoder:
    def __init__(self,directory):
        self.tokenizer=Tokenizer(directory/"tok512.bin")
        raw=(directory/"stories260K.bin").read_bytes()
        assert struct.unpack_from("<7i",raw)==(64,172,5,8,4,512,512)
        array=np.frombuffer(raw,"<f4",offset=28)
        start=0
        for key,shape in (("embed",(512,64)),("a",(5,64)),("q",(5,64,64)),("k",(5,32,64)),
                          ("v",(5,32,64)),("o",(5,64,64)),("f",(5,64)),("w1",(5,172,64)),
                          ("w2",(5,64,172)),("w3",(5,172,64)),("last",(64,)),
                          ("rope_cos",(512,4)),("rope_sin",(512,4))):
            n=int(np.prod(shape))
            setattr(self,key,array[start:start+n].reshape(shape))
            start+=n
        assert start==len(array)

    def forward(self,text):
        ids=self.tokenizer.encode(text)
        if len(ids)>128: raise ValueError("transformer context quota")
        x=self.embed[ids].copy()
        t=len(ids)
        angles=np.arange(t)[:,None]*10000.**(-np.arange(0,8,2)/8)
        cos=np.cos(angles).astype("f")[:,None,:]
        sin=np.sin(angles).astype("f")[:,None,:]
        def rotate(vector,heads):
            v=vector.reshape(t,heads,4,2)
            a,b=v[...,0],v[...,1]
            return np.stack((a*cos-b*sin,a*sin+b*cos),axis=-1).reshape(t,heads,8)
        mask=np.triu(np.ones((t,t),dtype=bool),k=1)
        for i in range(5):
            n=norm(x,self.a[i])
            q=rotate(n@self.q[i].T,8)
            k=rotate(n@self.k[i].T,4).repeat(2,axis=1)
            v=(n@self.v[i].T).reshape(t,4,8).repeat(2,axis=1)
            scores=np.einsum("thd,shd->hts",q,k)/np.sqrt(np.float32(8))
            scores[:,mask]=-np.inf
            prob=np.exp(scores-scores.max(axis=2,keepdims=True))
            prob/=prob.sum(axis=2,keepdims=True)
            ctx=np.einsum("hts,shd->thd",prob,v).reshape(t,64)
            x+=ctx@self.o[i].T
            n=norm(x,self.f[i])
            gate=n@self.w1[i].T
            x+=((gate/(1+np.exp(-gate)))*(n@self.w3[i].T))@self.w2[i].T
        hidden=norm(x[-1],self.last)
        return ids,hidden,self.embed@hidden
