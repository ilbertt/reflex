"""Post-lock probes only. No answers, case labels or selection on the GPU."""
import sys
from pathlib import Path
import torch
from ..native_modality_v17.train import run
from ..native_modality_v22.gpu import MODELS,backbone,read
from ..native_modality_v22.model import detach
from .network import FRACTIONS
from .train import conventional,load,predict


@torch.no_grad()
def replay(base,tok,rows):
    # External logical token V+i always addresses physical row i.
    # A full-size gather would duplicate gigabytes for an identity permutation.
    offset=base.config.vocab_size
    counts=[0,0]
    def inputs(_,args):
        ids=args[0]
        assert int(ids.min())>=0 and int(ids.max())<offset
        aliases=ids+offset
        counts[0]+=ids.numel()
        return (aliases-offset,)
    def outputs(layer,args,result):
        # Column i represents alias V+i. Softmax still has exactly V terms.
        alias=torch.nn.functional.linear(args[0],layer.weight,layer.bias)
        assert torch.equal(result,alias)
        best=result[:,-1].argmax(-1)
        assert torch.equal(best,alias[:,-1].argmax(-1)+offset-offset)
        counts[1]+=len(best)
        return alias
    hooks=[base.model.embed_tokens.register_forward_pre_hook(inputs),
           base.lm_head.register_forward_hook(outputs)]
    try:
        answer=conventional(base,tok,rows)
    finally:
        for hook in hooks:
            hook.remove()
    assert min(counts)>0
    return answer,counts


def main(folder,gen,out,model,arm):
    out.mkdir()
    base,tok=backbone(MODELS[model])
    sets=('test','fresh','history')
    report={}
    for part in sets:
        prompts=read(folder/f'public-{part}.json')
        assert all(set(r)=={'id','prompt'} for r in prompts)
        pred,counts=replay(base,tok,prompts)
        old=read(gen/f'direct/G-{part}.json')
        report[part]=dict(same=sum(old[k]==v for k,v in pred.items()),n=len(old),
                          input_tokens=counts[0],readouts=counts[1])
        run.save(out/f'alias-{part}.json',pred)
    run.save(out/'alias.json',report)
    net=load(base,tok,gen/f'{arm}-23')
    for part in sets:
        prompts=read(folder/f'public-{part}.json')
        original=read(gen/f'direct/G-{part}.json')
        # Preserve the raw answer including any formatting, without parsing it.
        items=[dict(id=r['id'],source=original[r['id']]['text']) for r in prompts]
        available=[t for t in items if t['source'].strip()]
        result=predict(net,tok,available,'T3') if available else {}
        for r in items:
            result.setdefault(r['id'],dict(stopped=False,tape=[],reason='empty'))
        run.save(out/f'via-{part}.json',result)
    # Separate time and curriculum from interface dependence. No adaptation
    # or selection on this sweep. Each fraction reuses the same final weights.
    detach(base)
    items=read(folder/'source-test.json')
    for name in ('C','D'):
        net=load(base,tok,gen/f'{name}-23')
        for percent in FRACTIONS:
            net.migrate(percent)
            run.save(out/f'{name}-{percent}.json',predict(net,tok,items,'T3'))
        detach(base)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:4]),*sys.argv[4:])
