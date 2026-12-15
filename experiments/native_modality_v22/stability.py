"""Independent v21 stability replay. Uses no v22 data, checkpoint or decisions."""
from pathlib import Path
import sys
from unittest.mock import patch
import torch
from torch.nn import functional as F
from ..native_modality_v21 import controller as old
from ..native_modality_v21.gpu import backbone,encode,read
from ..native_modality_v17.train.run import save


def study(root,out):
    out.mkdir()
    base,tok=backbone(('Qwen/Qwen2.5-Coder-0.5B-Instruct','ea3f2471cf1b1f0db85067f1ef93848e38e88c25'))
    train,dev=read(root/'wide.json'),read(root/'dev.json')
    inputs,_=encode(base,tok,train)
    held,_=encode(base,tok,dev)
    original_clip=torch.nn.utils.clip_grad_norm_
    original_controller=old.Controller
    for seed in (21,31,41):
        folder=out/str(seed)
        folder.mkdir()
        norms=[]
        snapshots=[]
        models=[]
        def factory(*args,**kwargs):
            instance=original_controller(*args,**kwargs)
            models.append(instance)
            return instance

        def gradient(*args,**kwargs):
            norm=original_clip(*args,**kwargs)
            norms.append(float(norm))
            return norm

        @torch.no_grad()
        def capture(opt,args,kwargs):
            step=len(norms)
            if step not in (100,200,400,600,800):
                return
            net=models[0]
            records=old.emit(net,*held)
            save(folder/f'{step}.json',{r['id']:p for r,p in zip(dev,records,strict=True)})
            ctx=net.context(*held)
            start=torch.zeros(len(dev),1,6,dtype=torch.long,device='cuda')
            start[:,:,0]=29
            z=net.predict(ctx,start)[1][:,0].float()
            gram=F.normalize(z)@F.normalize(z).T
            centered=z-z.mean(0)
            sv=torch.linalg.svdvals(centered)
            probs=sv.square()/sv.square().sum().clamp_min(1.e-12)
            snapshots.append(dict(step=step,mean_cosine=float((gram.sum()-len(dev))/(len(dev)*(len(dev)-1))),
                effective_rank=float(torch.exp(-(probs*probs.clamp_min(1.e-12).log()).sum())),
                norm_mean=sum(norms[-100:])/100,norm_max=max(norms[-100:]),
                clipped=sum(v>1. for v in norms[-100:])))

        class Watched(torch.optim.AdamW):
            def __init__(self,*args,**kwargs):
                super().__init__(*args,**kwargs)
                self.register_step_post_hook(capture)

        with patch.object(old,'Controller',factory),patch.object(torch.optim,'AdamW',Watched), \
             patch.object(torch.nn.utils,'clip_grad_norm_',gradient):
            model,meta=old.fit(train,inputs,'plain',800,seed,folder/'adapter.safetensors')
        save(folder/'trace.json',dict(fit=meta,gradients=norms,snapshots=snapshots))
        print(seed,meta['sha256'],flush=True)
        del model


if __name__=='__main__':
    study(*map(Path,sys.argv[1:]))
