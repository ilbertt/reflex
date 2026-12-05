"""Mechanism regression with an intentionally identical population and a single prior answer."""
import ctypes as C
import json
from pathlib import Path
import platform
import subprocess
import tempfile
from experiments.native_modality_v11.search.native import Candidate,Probe,program
from experiments.native_modality_v11.study.oracle import candidate_answer
from experiments.native_modality_v12.discovery.historical import Observe,Label,Result,unpack

HERE=Path(__file__).resolve().parent
EXP=HERE.parents[1]
def run():
    with tempfile.TemporaryDirectory() as work:
        folder=Path(work);stubs=folder/'receipts.c'
        stubs.write_text("""#include <string.h>
static int logbuf[18][16],count,width[18];
int v13_stopped(void){return 0;}
int v13_tracing(void){return 0;}
unsigned long long ticks(void){return 0;}
void v13_policy_charge(unsigned long long x,int n,int s){}
void vals(const char *tag,const int *values,int n){
    if ((!strcmp(tag,"COUNTERFACT")||!strcmp(tag,"COUNTERFACT_ROW"))&&count<18){
        memcpy(logbuf[count],values,n*sizeof(int));width[count++]=n;
    }
}
int get(int r,int c){return logbuf[r][c];}
""")
        lib=folder/'test.so';flags=['-dynamiclib','-fuse-ld=lld'] if platform.system()=='Darwin' else ['-shared']
        subprocess.run(['clang','-O2','-fPIC',*flags,'-I',EXP/'native_modality_v10/machine','-I',EXP/'native_modality_v11',
                        '-I',EXP/'native_modality_v12/discovery','-I',EXP/'native_modality_v9/guest',
                        HERE/'actions.c',HERE/'policy.c',stubs,'-o',lib],check=True)
        dll=C.CDLL(str(lib))
        dll.v13_witness.argtypes=[C.POINTER(Candidate),C.POINTER(C.c_int),C.c_int,C.POINTER(Label),C.c_int,
                                  C.c_int,Observe,C.POINTER(Probe),C.c_int,C.c_int]
        graph=[[1,0,0,0],[2,0,0,0],[6,0,1,0]]
        candidates=(Candidate*2)(*(Candidate(program(graph),1,i+1) for i in range(2)))
        prior=[2,0,0,0,0,0];labs=(Label*1)(Label(Probe(*prior),Result(0,2)));seen=[]
        @Observe
        def obs(_,p,q,r):
            coord=tuple(getattr(q.contents,k) for k,_ in Probe._fields_)
            actual=candidate_answer(unpack(p.contents),coord);r[0]=Result(*actual);seen.append(actual)
            return 0
        q=Probe()
        assert dll.v13_witness(candidates,(C.c_int*2)(0,1),2,labs,1,0,obs,C.byref(q),16,0)==1
        rec=[dll.get(0,i) for i in range(12)]
        alt=[[dll.get(1+i,j) for j in range(4)] for i in range(rec[-1])]
        coord=tuple(getattr(q,k) for k,_ in Probe._fields_)
        assert candidate_answer(alt,prior)==candidate_answer(graph,prior)==(0,2)
        assert candidate_answer(graph,coord)==tuple(rec[6:8])
        assert candidate_answer(alt,coord)==tuple(rec[8:10])!=tuple(rec[6:8])
        return dict(scope='host compiled guest witness constructor; synthetic equivalent population',prior=prior,
                    observed=[0,2],survivors=2,consensus_program=graph,alternative=alt,coord=coord,
                    consensus=rec[6:8],alternate=rec[8:10],numeric_witness_executions=len(seen))

if __name__=='__main__':print(json.dumps(run(),indent=2))
