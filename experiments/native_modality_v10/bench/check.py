"""Compare emitted programs, committed state transitions and execution results, ignoring clocks."""
import argparse
import gzip
import json
from pathlib import Path

def read(path):
    b=path.read_bytes()
    return json.loads(gzip.decompress(b) if path.suffix==".gz" else b)

def same_panel(original,fresh):
    assert len(original)==len(fresh)
    for a,b in zip(original,fresh,strict=True):
        for key in ("id","mode","program","verdict","sample_exact","examples"):
            assert a[key]==b[key],(a["id"],a["mode"],key)
        for phase in ("first","again"):
            for key in ("status","route","state"):
                assert a[phase][key]==b[phase][key],(a["id"],phase,key)
            # A different number of emulator workers repartitions the preceding cases.
            # The global counter depends on that history; compare this request's calls.
            assert [p[7] for p in a[phase]["profiles"]]==[p[7] for p in b[phase]["profiles"]]
        for r in (a,b):
            done=next(s for s in reversed(r["first"]["lines"]) if s.startswith("DONE "))
            forwards=int(done.split()[5])
            assert all(t["forward_count"]==forwards for t in r["executions"]),(r["id"],"routine inference")
        assert len(a["executions"])==len(b["executions"])
        for x,y in zip(a["executions"],b["executions"],strict=True):
            for key in ("text","status","actual","expected","prior_last"):
                assert x[key]==y[key],(a["id"],key)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--data",type=Path,required=True);p.add_argument("--fresh",type=Path,required=True)
    p.add_argument("--examples",action="store_true");a=p.parse_args()
    if a.examples:
        ref=read(a.data/"examples/guest-examples.json.gz");new=read(a.fresh/"guest-examples.json.gz")
        for k in ("0","1","3"):same_panel(ref[k],new[k])
    else:same_panel(read(a.data/"final-panel/records.json.gz"),read(a.fresh/"records.json.gz"))
    print("All regenerated programs, routes, state transitions and executed answers match.")
