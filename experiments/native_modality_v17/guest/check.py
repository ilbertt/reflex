"""Rescore the exported C decoder on Boat against the independently checked VM."""
import argparse
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

from experiments.native_modality_v16.study.oracle import machine, Program

ROOT=Path(__file__).resolve().parents[1]
V16=ROOT.parent/'native_modality_v16'
BRIDGE="""#include "guest/decoder.h"
int forward17(const struct model17 *m,unsigned long bytes,const char *s,
              struct r16_program *p,int *passes){
    return emit17(m,bytes,s,p,passes);
}
"""


def compare(pairs,student,out):
    blob=(student/'guest.bin').read_bytes()
    model=C.create_string_buffer(blob)
    sha=hashlib.sha256(blob).hexdigest()
    assert json.loads((student/'fit.json').read_text())['sha256']==sha
    trained={row['id']:row for row in json.loads((student/'predictions.json').read_text())}
    records=json.loads(pairs.read_text())
    assert len(records)==len(trained)
    with tempfile.TemporaryDirectory() as work:
        source=Path(work)/'probe.c'
        source.write_text(BRIDGE)
        so=source.with_suffix('.so')
        subprocess.run([os.environ.get('CC','cc'),'-std=c11','-O2','-Wall','-Wextra','-Werror',
                        '-ffp-contract=off','-fno-math-errno','-shared','-fPIC','-I',ROOT,'-I',V16,
                        source,V16/'abi/vm.c','-o',so,'-lm'],check=True)
        lib=C.CDLL(str(so))
        forward=lib.forward17
        forward.argtypes=[C.c_void_p,C.c_ulong,C.c_char_p,C.POINTER(Program),C.POINTER(C.c_int)]
        lib.r16_validate.argtypes=[C.POINTER(Program)]
        execute=machine(so)
        p=Program()
        passes=C.c_int()
        assert forward(model,len(blob)-1,b'one',p,passes)==1
        assert forward(model,len(blob),b'',p,passes)==1
        assert forward(model,len(blob),b'a'*1025,p,passes)==1
        details=[]
        counts={}
        for pair in records:
            pred=trained[pair['id']]
            result=forward(model,len(blob),pair['prompt'].encode('utf-8'),p,passes)
            rows=[list(p.rows[i]) for i in range(p.n)]
            stopped=not result
            parity=rows==pred['rows'] and (p.n if stopped else None)==pred['stop']
            valid=stopped and lib.r16_validate(p)==0
            exact=stopped and rows==pair['rows']
            bucket=counts.setdefault(pair['split'],dict(requests=0,parity=0,stopped=0,valid=0,exact=0,
                                                         correct=0,hidden_trials=0,calls=0))
            passed=0
            failure=None
            if valid:
                for xs,state,y,st in pair['cases'][3:]:
                    rc,got,next_state,after,used=execute(rows,xs,state)
                    if not rc and (got,next_state)==(y,st) and after==xs:
                        passed+=1
                    elif failure is None:
                        failure=dict(xs=xs,state=state,expected=[y,st],observed=[got,next_state],
                                     status=rc,mutated=after!=xs,used=used)
                    bucket['hidden_trials']+=1
            correct=valid and passed==len(pair['cases'])-3
            bucket['requests']+=1
            bucket['calls']+=passes.value
            for key,flag in zip(('parity','stopped','valid','exact','correct'),
                                (parity,stopped,valid,exact,correct),strict=True):
                bucket[key]+=int(flag)
            details.append(dict(id=pair['id'],rows=rows,passes=passes.value,rc=result,valid=valid,
                                exact=exact,correct=correct,passed=passed,first_failure=failure,parity=parity))
    out.mkdir(exist_ok=True,parents=True)
    for name,value in [('guest-check',dict(model_sha256=sha,split=counts)),('guest-details',details)]:
        (out/(name+'.json')).write_text(json.dumps(value,indent=2,sort_keys=True)+'\n')
    print(json.dumps(counts),flush=True)


if __name__=='__main__':
    if not __debug__:raise SystemExit('Checks require Python assertions')
    parser=argparse.ArgumentParser()
    for arg in ('pairs','student','out'):parser.add_argument(arg,type=Path)
    compare(**vars(parser.parse_args()))
