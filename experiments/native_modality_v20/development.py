"""RunPod. Replay the frozen seed-20 head on alternate development prompts."""
from pathlib import Path
import sys
from .rank import read,load,features,Rank,load_file,predict


def main(public,head,out):
    rows=read(public)
    assert len(rows)==192 and all(set(r)=={'id','request','public'} for r in rows)
    m,t=load('small')
    data=features(m,t,rows)
    net=Rank(data[0].size(-1)).cuda()
    net.load_state_dict(load_file(str(head)))
    predict(net.eval(),data,rows,out)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
