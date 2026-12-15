"""Additional exposure pair. Reuse the frozen 16k prefix and all exclusions."""
from pathlib import Path
import sys
import random
import tempfile
from ..native_modality_v19.judge import read,save
from ..native_modality_v17.corpus.build import engines
from .data import project,candidates,profile,exclusions


def prepare(pilot,initial,out):
    out.mkdir()
    train=initial/'train'
    chosen=read(train/'broad.json')
    done=set(chosen)
    assert len(done)==16000
    with tempfile.TemporaryDirectory() as tmp:
        vm=engines(Path(tmp))[0]
        sealed=pilot/'sealed'
        blocked=exclusions(vm,sum([read(sealed/f) for f in ('private.json','guest.json','dev.json')],[]))
        rows=list(candidates(pilot/'bank/experience.jsonl.gz',blocked))
        random.Random(2200).shuffle(rows)
        other=[r['id'] for r in rows if r['id'] not in done]
        keys=chosen+other[:48000]
        by_id={r['id']:r for r in rows}
        assert len(set(keys))==64000
        records=[by_id[k] for k in keys]
        assert profile(records)['flow']==profile(records[:4000])['flow']
        save(out/'profile.json',profile(records))
        save(out/'broad.json',keys)
        save(out/'dev.json',read(train/'dev.json'))
        save(out/'records.json',[project(r,vm) for r in records])


if __name__=='__main__':
    prepare(*map(Path,sys.argv[1:]))
