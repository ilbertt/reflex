"""Check fresh clean-tree pilots against the published optimizer and generation records."""
import argparse
import json
from pathlib import Path
import torch

def identical_state(left, right):
    """Compare nested checkpoint state including floating-point bit patterns."""
    if type(left) is not type(right):
        return False
    if isinstance(left, torch.Tensor):
        return (left.dtype == right.dtype and left.shape == right.shape and
                torch.equal(left.contiguous().reshape(-1).view(torch.uint8),
                            right.contiguous().reshape(-1).view(torch.uint8)))
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(identical_state(v, right[k]) for k,v in left.items())
    if isinstance(left, (tuple,list)):
        return len(left) == len(right) and all(identical_state(x,y) for x,y in zip(left,right))
    return left == right

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--original-runs',type=Path,required=True)
    p.add_argument('--original-results',type=Path,required=True)
    p.add_argument('--rerun',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--require-identical',action='store_true')
    a=p.parse_args()
    summary={}
    for arm in ('assembly','native'):
        def read(p):return [json.loads(l) for l in p.read_text().splitlines()]
        prior=read(a.original_results/f'pilot-{arm}.jsonl')
        fresh=read(a.rerun/f'{arm}.jsonl')
        if [r['id'] for r in prior]!=[r['id'] for r in fresh]:
            raise RuntimeError('cohort mismatch')
        left=torch.load(a.original_runs/f'pilot-{arm}/adapter.pt',map_location='cpu',weights_only=True)
        right=torch.load(a.rerun/f'{arm}/adapter.pt',map_location='cpu',weights_only=True)
        ref,out=left['parameters'],right['parameters']
        if ref.keys()!=out.keys():
            raise RuntimeError('parameter name mismatch')
        def trajectory(run):
            return [(v['step'],v['loss'],v['grad_norm'],v['target_tokens']) for v in run['history']]
        summary[arm]=dict(trials=len(fresh),functional_passes=sum(r['functional_pass'] for r in fresh),
              identical_outputs=sum(x['ids']==y['ids'] for x,y in zip(prior,fresh)),
              identical_outcomes=sum(x['functional_pass']==y['functional_pass'] for x,y in zip(prior,fresh)),
              training_steps=len(left['history']),identical_trajectory=trajectory(left)==trajectory(right),
              identical_optimizer=identical_state(left['optimizer'],right['optimizer']),
              identical_sampler=identical_state(left['sampler'],right['sampler']),
              parameter_tensors=len(ref),bit_identical_tensors=sum(identical_state(ref[k],out[k]) for k in ref),
              maximum_parameter_difference=max((ref[k]-out[k]).abs().max().item() for k in ref))
    a.out.write_text(json.dumps(summary,indent=2)+'\n')
    print(summary)
    if a.require_identical and not all(s['training_steps']==100 and s['identical_trajectory'] and
            s['identical_optimizer'] and s['identical_sampler'] and
            s['trials']==s['identical_outputs']==s['identical_outcomes']==24 and
            s['bit_identical_tensors']==s['parameter_tensors'] for s in summary.values()):
        raise SystemExit('determinism check failed')
if __name__=='__main__':main()
