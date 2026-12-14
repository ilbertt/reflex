"""Boat instrumentation of the real R16 interpreter for block transition records."""
import ctypes as C
from collections import Counter
import gzip
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from reflex.graph import lower
from ..native_modality_v16.study.oracle import machine

ABI = Path(__file__).resolve().parents[1] / "native_modality_v16/abi"
# Record the machine state before each step. No trace code in the boot image.
SNAPSHOT = """
        int *t=trace19[*used];
        t[0]=pc-1;t[1]=depth;t[2]=staged;
        for(int i=0;i<16;i++){
            t[3+i*2]=r[i].data;
            t[4+i*2]=r[i].stamp;
        }
        t[35]=0;
"""
WRITE = """
                t[35]=1;
                t[36]=ref.data;t[37]=ref.stamp;t[38]=idx.data;
                t[39]=v->cells[idx.data];t[40]=r[c].data;
"""


def engines(tmp):
    source = (ABI/'vm.c').read_text()
    for marker, insertion in [('(*used)++;', SNAPSHOT), ('v->cells[idx.data]=r[c].data;', WRITE)]:
        assert source.count(marker) == 1
        source = source.replace(marker, insertion+marker)
    traced = tmp/'trace.c'
    traced.write_text('int trace19[50000][41];\n'+source)
    for name,file in [('actual',ABI/'vm.c'), ('instrumented',traced)]:
        subprocess.run(['cc','-I',str(ABI),'-std=c11','-O2','-fPIC','-shared',str(file),
                        '-o',str(tmp/(name+'.so'))],check=True)
    lib = tmp/'instrumented.so'
    tape = ((C.c_int*41)*50000).in_dll(C.CDLL(str(lib)),'trace19')
    return machine(tmp/'actual.so'), machine(lib), tape


def coverage(actions, code):
    """Match the lowerer's explicit control terminators, including parallel copies."""
    blocks, pc, start = [], 0, None
    for i, row in enumerate(actions):
        if row[0] == 22:
            function = row[1]
        if row[0] == 23:
            start, label = i, row[1]
        if row[0] not in (13,14,15):
            continue
        remaining = 2 if row[0]==15 else 1
        initial = pc
        while remaining:
            if code[pc][0] in (13,14):
                remaining -= 1
            pc += 1
        assert code[pc-1][0]==(13 if row[0]==13 else 14)
        blocks.extend([(function,label,start,i)]*(pc-initial))
    assert pc == len(code)
    return blocks


def transitions(tape, result, code, scope):
    rc, answer, _, _, steps = result
    begin = 0
    writes = []
    for k in range(steps):
        t = tape[k]
        f, label, start, end = scope[t[0]]
        op, a, b, _ = code[t[0]]
        if t[35]:
            writes.append(t[36:41])
        last = k+1==steps
        if not last and op not in (12,13,14,15):
            continue
        nxt = None if last else tape[k+1]
        origin = tape[begin]
        event = dict(frame=t[1],block=[f,label],span=[start,end],pc=[origin[0],t[0]],
                     inputs=origin[3:35],outputs=None if last else nxt[3:35],
                     state=[origin[2],t[2] if last else nxt[2]],writes=writes,
                     op=op,edge=None if last else [*scope[nxt[0]][:2],nxt[0]],
                     zero=(t[3+2*a]==0 if op==15 else None),
                     fault=rc if last else 0,terminated=last,answer=answer if last and not rc else None)
        yield event
        writes = []
        begin = k+1


def record(pairs, out):
    out.mkdir(parents=True,exist_ok=True)
    counts, effects = Counter(), {}
    with tempfile.TemporaryDirectory() as work, gzip.open(out/'transitions.jsonl.gz','wt') as log:
        actual, traced, tape = engines(Path(work))
        for item in pairs:
            actions = item['actions']
            code = lower(actions)
            assert code == item['rows']
            scope = coverage(actions, code)
            labels = [-1]*len(actions)
            # Additional fixed signed-boundary probes are training-only.
            states = item['public'] + (item['hidden'][:6] if item['split']=='train' else [])
            for index, (xs, state, *truth) in enumerate(states):
                got = traced(code, xs, state)
                assert got == actual(code,xs,state) and list(got[:4])==truth
                events = list(transitions(tape,got,code,scope))
                for event in events:
                    counts['spans'] += 1
                    counts['writes'] += len(event['writes'])
                    counts['branches'] += event['op']==15
                    counts['faults'] += bool(event['fault'])
                    bits = (int(event['state'][0]!=event['state'][1]) |
                            2*bool(event['writes']) | 4*bool(event['zero']) |
                            8*event['terminated'] | 16*bool(event['fault']))
                    a,b = event['span']
                    for j in range(a,b+1):
                        labels[j] = max(0,labels[j]) | bits
                log.write(json.dumps(dict(id=item['id'],index=index,xs=xs,state=state,
                                          events=events,result=got),separators=(',',':'))+'\n')
                counts['runs'] += 1
            effects[item['id']] = labels
    (out/'effects.json').write_text(json.dumps(effects,sort_keys=True)+'\n')
    (out/'record.json').write_text(json.dumps(counts,sort_keys=True)+'\n')
    print(counts)


if __name__ == '__main__':
    record(json.loads(Path(sys.argv[1]).read_bytes()),Path(sys.argv[2]))
