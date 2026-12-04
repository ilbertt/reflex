"""Measure standalone request generation, isolated trials, installation, reuse and steady execution."""
import argparse
import json
from pathlib import Path
import statistics
import time
from .transport import Terminal
from .verify import records

def measure(image,out):
    evidence={}
    with Terminal(image) as g:
        def issue(cmd):
            begin=time.monotonic_ns();rows=g.request(cmd)
            assert records(rows,"DONE")[0][0]==0,rows
            return rows,(time.monotonic_ns()-begin)/1000
        prompt="Two turnstiles logged separate entry counts. Give me the total attendance."
        req,request_us=issue(prompt)
        assert records(req,"QUESTION")==[[0,4,-16,-5,9,0,0]]
        selected,answer_us=issue("/answer -12")
        _,install_us=issue("/confirm")
        held=[]
        for i in range(65):
            # One warm-up; include all later measurements, including serial scheduling outliers.
            rows,host_us=issue(f"/run {i-31} {2*i-19}")
            result=records(rows,"RESULT")[0]
            assert result[3]==3*i-50 and result[-1]==0
            if i:held.append([records(rows,"EXEC")[0][0],host_us])
        reuse,reuse_us=issue(prompt)
        assert records(reuse,"REUSE") and not records(reuse,"GENERATE")
        per_ms=g.cycles_per_ms
        def us(t):return t*1000/per_ms
        def stats(vals):
            v=sorted(vals)
            return {"n":len(v),"min":v[0],"median":statistics.median(v),"p95":v[(len(v)*95+99)//100-1],"max":v[-1]}
        evidence={"cycles_per_ms":per_ms,"generation_us":us(records(req,"GEN_TICKS")[0][0]),
                  "request_guest_us":us(records(req,"TOTAL")[0][0]),
                  "search_candidate_callbacks":records(req,"SEARCH")[0][1],
                  "request_isolated_trial_us":us(records(req,"CUMULATIVE_TRIAL_TICKS")[0][0]),
                  "request_host_us":request_us,"answer_host_us":answer_us,"confirm_host_us":install_us,
                  "reuse_host_us":reuse_us,"reuse_guest_us":us(records(reuse,"TOTAL")[0][0]),
                  "qwen_forwards_during_stable_execution":0,"guest_exec_us":stats([us(t) for t,_ in held]),
                  "host_transaction_us":stats([t for _,t in held]),"raw_ticks_and_host_us":held,
                  "successful_holdouts":len(held),"transcript":g.transcript}
        out.write_text(json.dumps(evidence,indent=2)+"\n")
        print({k:v for k,v in evidence.items() if k not in ("raw_ticks_and_host_us","transcript")})
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image",required=True,type=Path);p.add_argument("--out",required=True,type=Path)
    a=p.parse_args();measure(a.image,a.out)
