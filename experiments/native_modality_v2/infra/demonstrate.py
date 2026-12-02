"""Fresh creation and state edits. Retain every unsuccessful attempt."""
import json
from pathlib import Path
import subprocess
import sys

from study import BASE, RESULT, V2, obj


def main():
    s=obj(RESULT/"selection.json")
    winner=s["winner"]
    adapter=V2/"adapters"/(winner+".safetensors")
    # Prefer new held-out successes that read A; demonstration choice is post-evaluation.
    rows={r["id"]:r for r in map(json.loads,(V2/"data/verified.jsonl").read_text().splitlines())}
    achieved=[r for r in map(json.loads,(RESULT/"final"/(winner+".jsonl")).read_text().splitlines())
              if r["trial"]==0 and r["functional_pass"] and
              (rows[r["id"]]["oracle"].get("channel")=="A" or rows[r["id"]]["oracle"].get("selector")=="A")]
    achieved.sort(key=lambda r:(r["split"]!="held_out_family",r["id"]))
    candidates=[r["id"] for r in achieved[:3]]+["v2.signal_meter.rise.A.1","v2.signal_meter.integrate.A.1",
                                                  "word_calculator.add.low_byte.AB"]
    for key in dict.fromkeys(candidates):
        out=RESULT/"demos"/key
        if not (out/"verification.json").exists():
            subprocess.run([sys.executable,"evaluation/demo.py","--backbone",BASE,"--adapter",str(adapter),
                            "--id",key,"--out",str(out),"--max-tokens","384"])
        if (out/"verification.json").exists() and obj(out/"verification.json")["functional_pass"]:
            print("Fresh demonstration passed:",key,flush=True)
            return
    raise RuntimeError("all recorded model-led live application attempts failed")


if __name__=="__main__":
    main()
