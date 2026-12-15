"""RunPod-only experiment stages. Input directories contain no final evaluation answers."""
import argparse
import gc
import json
from pathlib import Path
from unittest.mock import patch
import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM,AutoTokenizer

from ..native_modality_v17.train import run
from ..native_modality_v19.learn import get_features
from ..native_modality_v20.diagnostic import CONTRACT
from .controller import fit,emit,load,synchronize,save,digest


def read(path):
    return json.loads(path.read_bytes())


def backbone(entry):
    name,revision=entry
    assert len(revision)==40
    tok=AutoTokenizer.from_pretrained(name,revision=revision,trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token_id=tok.eos_token_id
    base=AutoModelForCausalLM.from_pretrained(name,revision=revision,trust_remote_code=False,
        torch_dtype=torch.bfloat16,attn_implementation='sdpa',device_map={'':0},
        use_safetensors=True).eval().requires_grad_(False)
    return base,tok


def random_model(base):
    torch.manual_seed(21)
    with torch.device('cuda'):
        return AutoModelForCausalLM.from_config(base.config,torch_dtype=torch.bfloat16,
                attn_implementation='sdpa').eval().requires_grad_(False)


@torch.no_grad()
def encode(model,tok,rows,source=False):
    def forbid(*args):
        raise AssertionError('language projection accessed')
    hook=model.lm_head.register_forward_pre_hook(forbid)
    start=synchronize()
    try:
        if source:
            targets=[]
            projection=torch.randn(model.config.hidden_size,64,device='cuda',
                        generator=torch.Generator(device='cuda').manual_seed(2100))
            for batch in run.chunks(rows,32):
                x,m=get_features(model,tok,[r['source'] for r in batch])
                mean=(x*m[...,None]).sum(1)/m.sum(1,keepdim=True)
                targets.append(F.normalize(mean@projection,dim=-1))
            result=torch.cat(targets)
        else:
            result=get_features(model,tok,[r['request'] for r in rows])
    finally:
        hook.remove()
    return result,synchronize()-start


def predictions(net,data,rows,count,seed,obs=None):
    torch.manual_seed(seed+1)
    result={r['id']:[] for r in rows}
    for step in range(count):
        for r,rec in zip(rows,emit(net,*data,sample=step>0,obs=obs),strict=True):
            result[r['id']].append(rec)
    return result


def schedule(stage,n,primary):
    if stage=='pilot':
        yield 'pilot','wide',4,21,'plain',160
    elif stage=='development':
        for mode in ('plain','align','effect'):
            yield mode,'wide',n,21,mode,600
    elif stage=='repeat':
        yield 'repeat','wide',n,21,primary,800
    else:
        for seed in (21,31,41):
            for group in ('wide','narrow'):
                for size in (n,min(n//2,1000)):
                    yield f'{group}-{size}-{seed}',group,size,seed,primary,800
        for mode in ('plain','align','effect'):
            if mode!=primary:
                yield mode,'wide',n,21,mode,800
        for seed in (21,31,41):
            yield f'random-{seed}','random',n,seed,primary,800


def train(a,base,tok):
    # Never read the evaluation panel from the training path.
    wide=read(a.root/'wide.json')
    dev=read(a.root/'dev.json')
    n=len(wide)
    docs={}
    group=None
    for label,g,num,seed,mode,steps in schedule(a.stage,n,a.primary):
        target=a.out/label
        target.mkdir(exist_ok=False)
        if g!=group:
            if group is not None:
                del train_x,dev_x,teacher
                gc.collect()
                torch.cuda.empty_cache()
            group=g
            train_rows=wide if g!='narrow' else read(a.root/'narrow.json')
            if a.stage=='pilot':
                train_rows=sorted(train_rows,key=lambda r:len(r['actions']))[:4]
                dev=train_rows
            encoder=random_model(base) if g=='random' else base
            train_x,train_secs=encode(encoder,tok,train_rows)
            dev_x,dev_secs=encode(encoder,tok,dev)
            teacher=None
            teach_secs=0
        if mode=='align' and teacher is None:
            teacher,teach_secs=encode(encoder,tok,train_rows,True)
        path=target/'adapter.safetensors'
        net,stats=fit(train_rows[:num],tuple(t[:num] for t in train_x),mode,steps,seed,path,
            teacher=teacher[:num] if mode=='align' else None)
        preds=predictions(net,dev_x,dev,1,seed)
        save(target/'development.json',preds)
        stats.update(train_features=train_secs,dev_features=dev_secs,
            teacher_seconds=teach_secs if mode=='align' else 0,
            training_ids=digest(a.root/('narrow.json' if g=='narrow' else 'wide.json')))
        if a.stage=='pilot':
            from ..native_modality_v19.live import number
            exact=sum(preds[r['id']][0]['actions']==number(r['actions'])[0] and
                      preds[r['id']][0]['stopped'] for r in dev)
            stats['exact']=exact
            print('training pilot',exact,flush=True)
        docs[label]=stats
        save(a.out/'fits.json',docs)
        if a.stage=='pilot' and exact<4:
            raise RuntimeError('pilot failed')


def repair(a,base,tok):
    rows=read(a.root/'errors.json')
    assert len(rows)>0
    inputs,elapsed=encode(base,tok,rows)
    obs=torch.tensor([r['observation'] for r in rows],device='cuda',dtype=torch.float32)
    net,stats=fit(rows,inputs,'repair',400,21,a.out/'adapter.safetensors',obs=obs,warm=a.head)
    save(a.out/'fit.json',dict(stats,prefill=elapsed))


def text(a,base,tok,rows):
    # No public expected outputs in the first-attempt comparison.
    with patch.object(run,'CONTRACT',CONTRACT),torch.no_grad():
        data,stats=run.text_predict(base,tok,[dict(id=r['id'],prompt=r['request']) for r in rows],1)
    save(a.out/'text.json',{r['id']:[dict(text=r['text'][0])] for r in data})
    save(a.out/'timing.json',stats)


def infer(a,base,tok):
    rows=read(a.root/'prompts.json')
    assert all(set(r)=={'request','id'} for r in rows)
    if a.stage=='v20':
        from ..native_modality_v20.rank import Rank,features,predict,load_file
        assert digest(a.head)=='db1e2ba68bfa22b363f93028ab7c5055b324bb17828f30673afa0a92c484ab12'
        x=features(base,tok,rows)
        net=Rank(x[0].shape[-1]).cuda()
        net.load_state_dict(load_file(str(a.head)))
        return predict(net.eval(),x,rows,a.out/'rank.json')
    if a.stage=='text':
        return text(a,base,tok,rows)
    if a.stage=='correct':
        data,elapsed=encode(base,tok,rows)
        seen=read(a.root/'observations.json')
        obs=torch.tensor([seen[r['id']] for r in rows],device='cuda',dtype=torch.float32)
        net=load(a.head,data[0].size(-1),'cuda')
        for arm,signal in [('learned',obs),('wrong_observation',obs.roll(1,0)),
                           ('blind',torch.zeros_like(obs))]:
            save(a.out/(arm+'.json'),predictions(net,data,rows,1,21,signal))
        return
    fits=read(a.head/'fits.json')
    timing={}
    for random in (False,True):
        names=[name for name in fits if name.startswith('random-')==random]
        if not names:
            continue
        encoder=random_model(base) if random else base
        features,elapsed=encode(encoder,tok,rows)
        for name in names:
            stats=fits[name]
            path=a.head/name/'adapter.safetensors'
            assert digest(path)==stats['sha256']
            net=load(path,features[0].size(-1),'cuda')
            main=(name==a.primary or name=='repeat')
            records=predictions(net,features,rows,4 if main else 1,stats['seed'])
            for seq in records.values():
                seq[0]['prefill']=elapsed/len(rows)
            save(a.out/(name+'.json'),records)
            if main:
                save(a.out/'shuffled.json',predictions(net,tuple(t.roll(1,0) for t in features),rows,1,stats['seed']))
            timing[name]=dict(prefill=elapsed,forwards=sum(p['passes'] for candidates in records.values() for p in candidates),
                seconds=sum(p['seconds'] for candidates in records.values() for p in candidates))
            print(name,timing[name],flush=True)
    save(a.out/'timing.json',timing)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=('pilot','development','full','repeat','repair','text','infer','correct','v20'))
    parser.add_argument('root',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('model')
    parser.add_argument('revision')
    parser.add_argument('--primary')
    parser.add_argument('--head',type=Path)
    a=parser.parse_args()
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    a.out.mkdir(parents=True,exist_ok=False)
    save(a.out/'provenance.json',dict(model=a.model,revision=a.revision,stage=a.stage,primary=a.primary,
            gpu=torch.cuda.get_device_name(),torch=str(torch.__version__)))
    model,tokenizer=backbone((a.model,a.revision))
    if a.stage in ('pilot','development','full','repeat'):
        train(a,model,tokenizer)
    elif a.stage=='repair':
        repair(a,model,tokenizer)
    else:
        infer(a,model,tokenizer)
