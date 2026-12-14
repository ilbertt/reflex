"""RunPod only. Matched offline text control. No graph policy imports this module."""
from argparse import Namespace
import json
from pathlib import Path
import sys
from unittest.mock import patch

from ..native_modality_v17.train import run
from ..native_modality_v18.learn import CONTRACT


def launch(pairs, out):
    items = json.loads(pairs.read_bytes())
    # No held-out answer, example output, or graph is supplied to text generation.
    records = [dict(id=r['id'], prompt=r['request'], split=r['split'],
                    rows=r['rows'] if r['split']=='train' else [],
                    text=r['source'] if r['split']=='train' else '')
               for r in items]
    feedback = {r['id']:r['public'] for r in items}
    predict = run.text_predict
    def matched(model, tok, test, alternatives):
        # Three independent proposals and a fourth with the identical three examples.
        count = 0
        def step(*args):
            nonlocal count
            count += 1
        hook = model.lm_head.register_forward_pre_hook(step)
        try:
            rows, stats = predict(model,tok,test,3)
            extra = []
            for r in test:
                examples = [f"xs={x!r}, s={s} gives ({y}, {st}) and xs={xs!r}"
                            for x,s,rc,y,st,xs in feedback[r['id']] if rc==0]
                extra.append(dict(id=r['id'],prompt=r['prompt']+'\n'+'\n'.join(examples)))
            revised, extra_stats = predict(model,tok,extra,1)
        finally:
            hook.remove()
        for a,b in zip(rows,revised,strict=True):
            assert a['id']==b['id']
            a['text'].extend(b['text'])
            assert len(a['text'])==4
        stats.update(trajectories=len(test)*4, batched_head_calls=count,
                     initial_seconds=stats['free_seconds'], feedback_seconds=extra_stats['free_seconds'],
                     free_seconds=stats['free_seconds']+extra_stats['free_seconds'])
        return rows, stats
    args=Namespace(model='small', seed=19, steps=400, batch=16, pairs=pairs, local=None,
                   out=out, stage='full', arms=['unadapted','text'], alternatives=4)
    with patch.object(run,'CONTRACT',CONTRACT), patch.object(run,'read',return_value=records), \
         patch.object(run,'text_predict',matched):
        run.run(args)


if __name__=='__main__':
    launch(*map(Path,sys.argv[1:]))
