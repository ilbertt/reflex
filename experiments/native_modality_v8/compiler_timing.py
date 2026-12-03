"""Measure guest COMMIT separately from the other validation and transaction work."""
import argparse
import json
from pathlib import Path
import statistics
from .machine.transport import Terminal
from .demo import INITIAL,nums


def measure(image):
    rows=[]
    for trial in range(7):
        with Terminal(image) as device:
            for name,text in (("construction",INITIAL),("modification","Set the maximum wait to 573 ms.")):
                lines=device.request(text)
                assert nums(lines,"DONE")[0][0]==0
                ticks=nums(lines,"COMPILE")[0][0]
                transaction=nums(lines,"TIMING")[0][3]
                assert 0<ticks<=transaction
                rows.append(dict(trial=trial,phase=name,compile_ticks=ticks,all_transaction_ticks=transaction,
                                 tsc_per_ms=device.cycles_per_ms,compile_ms=ticks/device.cycles_per_ms))
    return dict(observations=rows,median_ms={key:statistics.median(r["compile_ms"] for r in rows if r["phase"]==key)
                                             for key in ("construction","modification")})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    stats=measure(a.image)
    a.out.write_text(json.dumps(stats,sort_keys=True,indent=2)+"\n")
    print(stats["median_ms"])
