"""Replay v13 ranked numerical queues against exported weights without running synthesis."""
import argparse
import ctypes as C
import gzip
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from .train import HERE, EXP, I, F

def load_readout(folder):
    library=folder/'readout.so'
    options=['-dynamiclib','-fuse-ld=lld'] if sys.platform=='darwin' else ['-shared']
    subprocess.run(['clang','-O2','-fPIC','-ffp-contract=off',*options,
                    '-I',EXP/'native_modality_v10/machine','-I',EXP/'native_modality_v11',
                    '-I',EXP/'native_modality_v12/discovery',HERE/'policy.c','-o',library],check=True)
    lib=C.CDLL(str(library));fn=lib.v13_score
    fn.argtypes=[C.c_char_p,*([C.POINTER(I)]*3),I,I];fn.restype=F
    return fn

def scores(fn,text,feedback,option):
    graph=option['rows'];raw=option['option']
    g=(I*65)(len(graph),*[v for row in graph for v in row])
    f=(I*7)(*raw[7:14]);l=(I*24)(*[v for row in feedback for v in row])
    return [fn(text.encode(),g,f,l,len(feedback),c) for c in range(4)]

def analyze(serial,judge=None):
    with tempfile.TemporaryDirectory() as work:
        fn=load_readout(Path(work))
        prompt=None;feedback=[];query=None;queue=[];groups=[]
        for r in serial:
            line=r['line'];parts=line.split()
            if r['direction']=='human':
                if line.startswith('/answer ') and query is not None:
                    v=parts[1];feedback.append(query+([6,0] if v=='overflow' else [0,int(v)]))
                elif not line.startswith('/') or line.startswith('/replace '):
                    prompt=line.removeprefix('/replace ');feedback=[];query=None
                continue
            if line.startswith('QUESTION '):query=list(map(int,parts[2:]))
            if line.startswith('ACTION_OPTION '):
                row=list(map(int,parts[1:]));assert len(row)==16
                if row[1]==0:queue=[]
                queue.append(dict(option=row,rows=[]))
            if line.startswith('OPTION_ROW '):
                queue[-1]['rows'].append(list(map(int,parts[1:])))
                row=queue[-1]['option']
                if row[2]==len(queue) and len(queue[-1]['rows'])==row[-1] and row[4]:
                    by_action=[scores(fn,prompt,feedback,a) for a in queue]
                    win=[max(range(len(queue)),key=lambda i:by_action[i][c]) for c in range(4)]
                    # The serial queue can come from any of the three active neural controls.
                    costs=[[abs(int(s[c]*1024)-a['option'][14]) for s,a in zip(by_action,queue,strict=True)] for c in (0,2,3)]
                    assert any(max(e)<=1 and win[c]==row[3] for e,c in zip(costs,(0,2,3),strict=True))
                    groups.append(dict(width=len(queue),selected=row[3],fixed=0,prompt_permuted=win[2],
                                       feedback_permuted=win[3],normal=win[0],feedback=len(feedback)))
                    if judge:
                        verdicts=[judge.score(a['rows']) for a in queue]
                        for selector,chosen in [('fixed',0),('normal',win[0]),('prompt_permuted',win[2]),('feedback_permuted',win[3])]:
                            verdict=verdicts[chosen]
                            groups[-1][selector+'_pass_fraction']=1-sum(verdict['errors'].values())/verdict['test_count']
                            groups[-1][selector+'_exact']=verdict['exact']
    utility={}
    if judge and groups:
        for selector in ('fixed','normal','prompt_permuted','feedback_permuted'):
            utility[selector]=dict(mean_pass_fraction=sum(r[selector+'_pass_fraction'] for r in groups)/len(groups),
                                  fully_correct_selections=sum(r[selector+'_exact'] for r in groups))
    return dict(queues=len(groups),options=sum(r['width'] for r in groups),historical_utility=utility,
                rank_differs_from_fixed=sum(r['normal']!=0 for r in groups),
                rank_differs_with_prompt_permutation=sum(r['normal']!=r['prompt_permuted'] for r in groups),
                rank_differs_with_feedback_permutation=sum(r['normal']!=r['feedback_permuted'] for r in groups),
                matched_transport_readout=True,decisions=groups)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('trace',type=Path);p.add_argument('--out',type=Path)
    a=p.parse_args()
    with (gzip.open(a.trace,'rt') if a.trace.suffix=='.gz' else a.trace.open()) as f:data=json.load(f)
    result=analyze(data.get('serial',data.get('transcript',[])));assert result['queues']
    if a.out:a.out.write_text(json.dumps(result,indent=2)+'\n')
    print({k:v for k,v in result.items() if k!='decisions'})
