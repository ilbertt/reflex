"""One numerical action per autoregressive position. No source decoder here."""
import math
import torch
from torch import nn
import torch.nn.functional as F

LIMIT, OFFSET, WIDTH = 40, 16, 80
# Blank, destination, scalar input, reference, literal, target, type tag,
# polymorphic argument. The register file itself is dynamically tagged.
DOMAINS = {0:[0],1:range(16),2:range(16),3:range(16),
           4:range(-16,64),5:range(LIMIT),6:[1,2],7:range(16)}
ROLES = [
    (0,0,0), (1,0,0), (1,3,0), (1,0,0), (2,0,0), (1,4,0),
    (1,2,2), (1,2,2), (1,2,2), (1,2,2), (1,2,2), (1,7,0),
    (1,5,7), (2,0,0), (5,0,0), (2,5,0), (1,2,6), (3,0,0),
    (1,3,2), (3,2,2), (1,2,2), (1,2,2)
]


class Delta(nn.Module):
    """Float master weights, low-rank residual in a frozen Qwen projection."""
    def __init__(self, base, rank=8):
        super().__init__()
        self.base = base
        self.left = nn.Parameter(torch.empty(rank,base.in_features))
        nn.init.kaiming_uniform_(self.left,a=math.sqrt(5))
        self.right = nn.Parameter(torch.zeros(base.out_features,rank))

    def forward(self,x):
        residual=F.linear(F.linear(x,self.left.to(x.dtype)),self.right.to(x.dtype))
        return self.base(x)+residual*2


def adapt(model, enabled):
    block=model.model.layers[-1]
    for sub,names in ((block.self_attn,['q_proj','v_proj','o_proj']),
                      (block.mlp,['down_proj'])):
        for name in names:
            layer=getattr(sub,name)
            if isinstance(layer,Delta):
                layer=layer.base
            if enabled:
                layer=Delta(layer).to(layer.weight.device)
            setattr(sub,name,layer)


def finish(model,h,valid):
    """Match Qwen 2.5/transformers 4.51.3 on arbitrary masked row prefixes."""
    pos=(valid.long().cumsum(1)-1).clamp(min=0)
    rotary=model.model.rotary_emb(h,pos)
    n=h.size(1)
    causal=torch.ones((n,n),device=h.device,dtype=torch.bool).tril()
    allow=causal[None,None,:,:]&valid[:,None,None,:]
    mask=torch.zeros(allow.shape,device=h.device,dtype=h.dtype)
    mask.masked_fill_(~allow,torch.finfo(h.dtype).min)
    out=model.model.layers[-1](h,attention_mask=mask,position_ids=pos,
          position_embeddings=rotary,use_cache=False,output_attentions=False)
    return model.model.norm(out[0])


def draw(logits,greedy):
    if greedy is None:
        return logits.argmax(-1)
    # First trajectory is always greedy. Sample alternative values from top 4.
    scores,indices=(logits/0.8).topk(4,dim=-1)
    noise=-torch.empty_like(scores).exponential_().log()
    choice=indices.gather(-1,(scores+noise).argmax(-1,keepdim=True)).squeeze(-1)
    return torch.where(greedy,logits.argmax(-1),choice)


class Native(nn.Module):
    def __init__(self,model,structured=True,distill=False,d=128):
        super().__init__()
        self.model=model
        self.structured=structured
        self.distill=distill
        h=model.config.hidden_size
        self.fields=nn.Embedding(WIDTH*3,d)
        self.operations=nn.Embedding(23,d) # 0 stop; 22 BOS
        self.position=nn.Embedding(LIMIT+1,d)
        self.incoming=nn.Linear(d,h,bias=False)
        self.reduce=nn.Linear(h,d,bias=False)
        self.query=nn.Linear(d,d)
        self.combine=nn.Sequential(nn.Linear(3*d,d),nn.LayerNorm(d),nn.GELU())
        self.gru=nn.GRU(d,d,batch_first=True)
        self.mix=nn.Sequential(nn.Linear(2*d,d),nn.LayerNorm(d),nn.GELU())
        self.op=nn.Linear(d,22)
        self.head=nn.Linear(d,3*d)
        self.roles=nn.Embedding(8,d)
        self.pointer=nn.Linear(d,d,bias=False)
        roles=torch.tensor(ROLES)
        valid=torch.tensor([[n-OFFSET in DOMAIN for n in range(WIDTH)] for DOMAIN in DOMAINS.values()])
        self.register_buffer('role',roles)
        self.register_buffer('allowed',valid)
        self.register_buffer('shift',torch.arange(3)*WIDTH+OFFSET)
        if distill:
            self.teacher_proj=nn.Linear(h,d,bias=False)
            self.teacher_norm=nn.LayerNorm(d)

    def decode_prefix(self,prompt,valid,prefix,scale):
        # A Qwen prompt can be cached exactly: no earlier layer has any deltas.
        batch,length,_=prefix.shape
        op=self.operations(prefix[:,:,0])
        fields=self.fields(prefix[:,:,1:]+self.shift).sum(-2)
        start=self.operations.weight[22].view(1,1,-1).expand(batch,1,-1)
        shape=torch.arange(length+1,device=prefix.device)
        x=torch.cat([start,(op+fields)*0.5],dim=1)+self.position(shape)
        row=F.layer_norm(self.incoming(x),(prompt.size(-1),))*scale
        all_states=torch.cat([prompt,row.to(prompt.dtype)],1)
        all_valid=F.pad(valid,(0,length+1),value=True)
        hidden=finish(self.model,all_states,all_valid)
        # Keep every request position. The row query attends only to human tokens.
        task=self.reduce(F.layer_norm(prompt.float(),(prompt.size(-1),)))
        weight=self.query(x)@task.transpose(1,2)/math.sqrt(x.size(-1))
        attended=weight.masked_fill(~valid[:,None,:],-1e4).softmax(-1)@task
        r=self.reduce(F.layer_norm(hidden[:,prompt.size(1):].float(),(prompt.size(-1),)))
        joint=self.combine(torch.cat([r,x,attended],-1))
        context,_=self.gru(joint)
        return self.mix(torch.cat([joint,context],-1))

    def privileged(self,teacher):
        return self.teacher_norm(self.teacher_proj(F.layer_norm(teacher.float(),(teacher.size(-1),))))

    def pointers(self,z,opcode):
        # Three ordered queries point into the corresponding input embeddings.
        queries=self.head(z).unflatten(-1,(3,-1))
        role=self.role[opcode]
        if self.structured:
            queries=queries+self.operations(opcode).unsqueeze(-2)+self.roles(role)
        q=self.pointer(F.gelu(queries))
        keys=self.fields.weight.view(3,WIDTH,-1)
        score=torch.einsum('...fd,fkd->...fk',q,keys)/math.sqrt(z.size(-1))
        if self.structured:
            score=score.masked_fill(~self.allowed[role],-1e4)
        return score

    def row(self,z,condition=None,greedy=None):
        code=draw(self.op(z),greedy) if condition is None else condition
        score=self.pointers(z,code)
        fields=draw(score,None if greedy is None else greedy[...,None])-OFFSET
        fields=fields.masked_fill((code==0)[...,None],0)
        return torch.cat([code[...,None],fields],-1)

    def objective(self,z,gold,supervised):
        opcode=gold[:,:,0]
        codes=self.op(z)
        scores=self.pointers(z,opcode)
        op_loss=F.cross_entropy(codes.transpose(1,2),opcode,reduction='none')
        bind=F.cross_entropy(scores.flatten(0,2),gold[:,:,1:].reshape(-1)+OFFSET,
                             reduction='none').view_as(gold[:,:,1:])
        active=(self.role[opcode]!=0) if self.structured else (opcode>0)[...,None].expand_as(bind)
        active=active&supervised[...,None]
        return (op_loss*supervised).sum()/supervised.sum()+(bind*active).sum()/active.sum().clamp_min(1)

    def loss(self,prompt,valid,gold,supervised,scale,teacher):
        z=self.decode_prefix(prompt,valid,gold[:,:-1],scale)
        loss=self.objective(z,gold,supervised)
        if self.distill:
            aux=self.privileged(teacher)
            teacher_loss=self.objective(aux,gold,supervised)
            align=1-F.cosine_similarity(z,aux.detach(),dim=-1)
            loss=loss+0.2*teacher_loss+0.35*(align*supervised).sum()/supervised.sum()
        return loss

    @torch.no_grad()
    def rollout(self,prompt,valid,scale,alternatives=4):
        # The free path accepts only the human-request states and model scale.
        x=prompt.repeat_interleave(alternatives,0)
        mask=valid.repeat_interleave(alternatives,0)
        greedy=torch.arange(len(x),device=x.device)%alternatives==0
        prefix=torch.empty((len(x),0,4),dtype=torch.long,device=x.device)
        stopped=torch.zeros_like(greedy)
        for step in range(LIMIT+1):
            z=self.decode_prefix(x,mask,prefix,scale)[:,-1]
            row=self.row(z,greedy=greedy)
            stopped=stopped|(row[:,0]==0)
            prefix=torch.cat([prefix,row.masked_fill(stopped[:,None],0)[:,None,:]],1)
            if stopped.all().item():break
        return prefix.view(len(prompt),alternatives,-1,4).tolist(),step+1
