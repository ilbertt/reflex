"""Separate teacher diagnostics using actual v22 translator source input."""
from pathlib import Path
import statistics
import sys
from ..native_modality_v19.judge import read,save


def measure(prior,regen):
    old=read(prior/'gen/privileged/translate/diagnostics.json')
    fresh=read(regen/'historical/translation22.json')
    pred=fresh['records']
    assert len(pred)==64 and set(pred)==set(old)
    assert len(fresh['lengths']['fit22'])==4000 and len(fresh['lengths']['privileged'])==64
    def totals(rows):
        return {k:[sum(x['teacher'][k][j] for x in rows.values()) for j in (0,1)]
                for k in ('fields','op')}
    keys=('stopped','actions','tape','intent','error')
    changed=[i for i in old if any(old[i]['translation'].get(k)!=pred[i]['free'].get(k) for k in keys)]
    return dict(teacher_source=totals(pred),teacher_W2=totals(old),changed=changed,
                length_min_median_max={k:[min(v),statistics.median(v),max(v)]
                                       for k,v in fresh['lengths'].items()})


if __name__=='__main__':
    data=measure(*map(Path,sys.argv[1:3]))
    save(sys.argv[3],data)
    print(data)
