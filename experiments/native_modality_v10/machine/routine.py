"""Known parameterized x+y routine vs a freshly inferred program through the same guest executor."""
import argparse
import gzip
import json
from pathlib import Path
import random
from statistics import median
import time

from .transport import Terminal
from .verify import values


def run(image,fixture):
    rng=random.Random(137)
    inputs=[(rng.randint(-10000,10000),rng.randint(-10000,10000)) for _ in range(64)]
    records=[]
    for trial in range(3):
        kinds=["foundation","hierarchy_memory","parameterized"]
        for kind in kinds[trial:]+kinds[:trial]:
            is_fixture=kind=="parameterized"
            prompt="fixture-add" if is_fixture else "Add x and y."
            with Terminal(fixture if is_fixture else image) as guest:
                guest.request("/mode "+("1" if kind=="foundation" else "3"))
                start=time.monotonic_ns()
                first=guest.request(prompt)
                install_ms=(time.monotonic_ns()-start)/1e6
                valid=values(first,"DONE")[0]==0
                rows=[list(map(int,l.split()[1:])) for l in first if l.startswith("ROW ")]
                source=values(first,"ROUTE")[0]
                expected=[]
                event_costs=[]
                runtime_ticks=[]
                for x,y in inputs:
                    start=time.monotonic_ns()
                    obs=guest.request(f"/run {x} {y}")
                    event_costs.append((time.monotonic_ns()-start)/1e6)
                    rc,_,_,value,*_=values(obs,"RESULT")
                    runtime_ticks.append(values(obs,"EXEC")[0])
                    expected.append([x,y,value,rc,int(rc==0 and value==x+y)])
                first_state=values(guest.request("/inspect"),"STATE")
                start=time.monotonic_ns()
                repeated=guest.request(prompt)
                repeat_ms=(time.monotonic_ns()-start)/1e6
                memory=values(guest.request("/inspect"),"STORAGE")
                records.append(dict(trial=trial,kind=kind,fixture=is_fixture,boot_ms=guest.boot_ns/1e6,
                       prompt=prompt,valid=valid,rows=rows,route=source,install_ms=install_ms,
                       installation_response=first,first_state=first_state,numeric_inputs=expected,
                       n_exact=sum(r[-1] for r in expected),numeric_wall_ms=event_costs,
                       numeric_execution_ticks=runtime_ticks,tsc_per_ms=guest.cycles_per_ms,
                       repeated_response=repeated,repeat_ms=repeat_ms,storage=memory))
    def summarize(group):
        return dict(n_trials=len(group),n_scalar=sum(len(r["numeric_inputs"]) for r in group),
                    exact=sum(r["n_exact"] for r in group),
                    median_boot_ms=median(r["boot_ms"] for r in group),
                    median_install_ms=median(r["install_ms"] for r in group),
                    median_repeat_ms=median(r["repeat_ms"] for r in group),
                    cache_hits=sum(values(r["repeated_response"],"ROUTE")==[0] for r in group),
                    median_numeric_roundtrip_ms=median(v for r in group for v in r["numeric_wall_ms"]),
                    median_execution_us=median(t*1000/r["tsc_per_ms"] for r in group for t in r["numeric_execution_ticks"]))
    stats={k:summarize([r for r in records if r["kind"]==k]) for k in ("foundation","hierarchy_memory","parameterized")}
    assert stats["parameterized"]["exact"]==192 and stats["parameterized"]["cache_hits"]==3
    return dict(observed=stats,scalar_values_per_trial=len(inputs),
                parameterized_baseline="Conformance-only, preselected x+y graph; ordinary compiled routine with X and Y supplied as parameters. Fixture profiling sentinels do not represent real neural calls.",records=records)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("image","fixture","out"):p.add_argument("--"+name,required=True,type=Path)
    a=p.parse_args()
    evidence=run(a.image,a.fixture);a.out.mkdir(exist_ok=True,parents=True)
    (a.out/"routine.json.gz").write_bytes(gzip.compress(json.dumps(evidence,sort_keys=True,separators=(",",":")).encode(),mtime=0))
    (a.out/"routine-summary.json").write_text(json.dumps(evidence["observed"],indent=2,sort_keys=True)+"\n")
    print(evidence["observed"])
