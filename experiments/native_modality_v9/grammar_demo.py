"""Fresh unseeded model construction and state-dependent edit using the constrained decoder."""
import argparse
import json
from pathlib import Path
from .demo import guard,numbers,write_cast
from .guest.transport import Terminal


def run(image,out):
    out.mkdir(parents=True,exist_ok=True)
    guard(image)
    prompts=["Prioritize indexing and set the batch floor to 17 ms.",
             "If image work has priority, set the batch floor to 7 ms; otherwise, set the maximum wait to 7 ms.",
             "Batch as before, but nobody should still be waiting once five seconds have passed.",
             "A worker dying should wake this up. A cancellation should no longer do so. Preserve the waits."]
    rows=[]
    with Terminal(image) as device:
        for i,prompt in enumerate(prompts):
            lines=device.request(prompt)
            actions=numbers(lines,"ACTION");callbacks=[]
            if actions and not actions[-1][0] and 0<actions[-1][3]<=1000:
                callbacks=numbers([device.wait_event(8)],"EVENT")
            rows.append(dict(prompt=prompt,lines=lines,callbacks=callbacks))
            print(i,numbers(lines,"STATE")[-1],numbers(lines,"ROW"),flush=True)
        assert numbers(rows[0]["lines"],"STATE")[-1]==[1,3,3,17,0,0,0]
        result=dict(created_from_empty=True,cases=rows,transcript=device.transcript,calibrated_cycles_per_ms=device.cycles_per_ms)
    write_cast(out/"grammar.cast",result["transcript"])
    (out/"grammar-demo.json").write_text(json.dumps(result,sort_keys=True,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();run(a.image,a.out)
