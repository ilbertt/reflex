"""Independent PyTorch/Transformers reference, optionally simulating the guest's W8A8 arithmetic."""
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForCausalLM,AutoTokenizer


def quant_rows(w):
    scale=w.abs().amax(dim=-1,keepdim=True)/127
    scale=torch.where(scale==0,torch.ones_like(scale),scale)
    return torch.round(w/scale).clamp(-127,127).to(torch.int8),scale


class QuantLinear(nn.Module):
    def __init__(self,src):
        super().__init__()
        self.weight=src.weight
        self.bias=src.bias

    def forward(self,x):
        scale=x.abs().amax(dim=-1,keepdim=True)/127
        scale=torch.where(scale==0,torch.ones_like(scale),scale)
        x=torch.round(x/scale).clamp(-127,127)*scale
        return F.linear(x,self.weight,self.bias)


class Features:
    """Raw human text is encoded without chat wrappers. Hidden taps span the entire input."""
    def __init__(self,model_dir,quant=True,device=None):
        path=Path(model_dir)
        self.device=device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True)
        self.model=AutoModelForCausalLM.from_pretrained(path,dtype=torch.float32,local_files_only=True,
                                                        attn_implementation="eager").model.eval()
        self.dim=self.model.config.hidden_size
        self.ffn_width=self.model.config.intermediate_size
        self.eps=self.model.config.rms_norm_eps
        self.gain=self.model.norm.weight.detach().float().numpy().copy()
        if quant:
            with torch.no_grad():
                for module in self.model.modules():
                    if isinstance(module,(nn.Linear,nn.Embedding)):
                        ints,scale=quant_rows(module.weight)
                        module.weight.copy_(ints.float()*scale)
                for parent in list(self.model.modules()):
                    for key,child in list(parent.named_children()):
                        if isinstance(child,nn.Linear):setattr(parent,key,QuantLinear(child))
        def capture(key):
            def hook(mod,args):self.states[key]=args[0]
            return hook
        self.states={}
        self.model.layers[-1].mlp.down_proj.register_forward_pre_hook(capture("ffn"))
        self.model.norm.register_forward_pre_hook(capture("prenorm"))
        self.model.to(self.device)

    @torch.inference_mode()
    def features(self,text):
        if not text.isascii() or not text or len(text)>1024:
            raise ValueError("outside ASCII input bound")
        inputs=self.tokenizer(text,add_special_tokens=False,return_offsets_mapping=True)
        ids=inputs["input_ids"]
        if len(ids)>128:raise ValueError("token quota")
        out=self.model(input_ids=torch.tensor([ids],device=self.device),use_cache=False)
        taps=dict(self.states, hidden=out.last_hidden_state)
        return dict(ids=np.array(ids,dtype=np.int32),ends=np.array([b for a,b in inputs["offset_mapping"]],dtype=np.int32),
                    **{k:v[0].detach().cpu().float().numpy().copy() for k,v in taps.items()})

    def word_logit(self,hidden,token):
        w=self.model.embed_tokens.weight[int(token)].detach().cpu().numpy()
        return float(np.dot(hidden,w))
