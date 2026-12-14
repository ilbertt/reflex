"""Small supervised perceptron bank. Train in a fixed order on independent fragments."""
import re
from .atoms import EXAMPLES,GROUPS

def features(s):
    words=re.findall(r'[a-z0-9]+',s.lower())
    return [h(' '.join(words[i:i+j])) for j in (1,2,3) for i in range(len(words)-j+1)]

def h(s):
    n=2166136261
    for b in s.encode():n=((n^b)*16777619)&0xffffffff
    return n

def fit():
    out={}
    for epoch in range(24):
        for a,b,s in EXAMPLES:
            xs=features(s)
            for x in xs:out.setdefault(x,[0]*17)
            offset=sum(map(len,GROUPS[:a]))
            scores=[sum(out[x][offset+i] for x in xs) for i in range(len(GROUPS[a]))]
            m=max((i for i in range(len(scores)) if i!=b),key=scores.__getitem__)
            if scores[b]-scores[m]<4:
                for x in xs:
                    out[x][offset+b]+=1
                    out[x][offset+m]-=1
    return out

if __name__=="__main__":
    print('static const struct feature16 {unsigned key; signed char weight[17];} model16[]={')
    for x,w in sorted(fit().items()):
        assert all(abs(n)<128 for n in w)
        print('{%du,{%s}},'%(x,','.join(map(str,w))))
    print('};')
