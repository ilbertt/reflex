"""Generate first, then link and validate the model's answer on held-back execution inputs."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import statistics
import time

ROOT=Path(__file__).resolve().parent
SPLITS=('train','validation','test','held_out_family')

def read_corpus(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line]

def panel(rows, split, limit):
    """Fixed task IDs, stratified by family, independent of all model scores."""
    groups=defaultdict(list)
    for row in rows:
        if row['split']==split:
            groups[row['family']].append(row)
    for group in groups.values():
        group.sort(key=lambda r:hashlib.sha256(('v1-panel-'+r['id']).encode()).digest())
    ordered=[]
    while any(groups.values()):
        for fam in sorted(groups):
            if groups[fam]:
                ordered.append(groups[fam].pop())
    return ordered[:limit] if limit else ordered

def execute(row,output,arm,*,hidden):
    if row["id"].startswith("blind."):
        from blind_audit import verify_blind as verify
    else:
        from corpus import verify
    from native_path import metrics_link
    from reference import assemble_measured
    start=time.perf_counter_ns()
    rec=dict(encoded=False,valid_abi=None,functional_pass=False,frames=0,error=None)
    try:
        if arm=='native':
            from grammar import Grammar
            g=Grammar()
            for word in output['ids']:
                g.push(word)
            import wire
            rec['valid_abi']=bool(output['ids'] and output['ids'][-1]==wire.COMMIT)
            code,stats=metrics_link(output['ids'])
            rec['link']=stats
        else:
            a=assemble_measured(output['source'])
            code=a.code
            if not code:
                raise ValueError('empty application')
            rec['link']=dict(instructions=a.instructions,code_bytes=len(code),parse_encode_link_ns=a.parse_encode_relocate_ns,
                             guest_setup_ns=a.guest_setup_ns)
    except (ValueError, KeyError, IndexError, UnicodeError) as e:
        if arm=='native' and rec['valid_abi'] is None:
            rec['valid_abi']=False
        rec.update(category='length' if output['stop_reason']=='length' else 'invalid_program',error=str(e),
                   construction_ns=time.perf_counter_ns()-start)
        return rec
    # Native construction time excludes verification of the already emitted grammar trace.
    rec.update(encoded=True,construction_ns=(stats['dispatch_ns'] if arm=='native' else time.perf_counter_ns()-start),
               code_sha256=hashlib.sha256(code).hexdigest(),code_bytes=len(code),
               reference_bytes_equal=code.hex()==row['code_hex' if arm=='native' else 'upstream_code_hex'])
    start=time.perf_counter_ns()
    obs=verify(row,code,hidden=hidden)
    rec.update(obs,execution_ns=time.perf_counter_ns()-start)
    rec['behavior_on_tapes']=rec['functional_pass']
    if output['stop_reason']=='length':
        rec.update(category='length',functional_pass=False)
    elif rec['functional_pass']:
        rec['category']='pass'
    elif rec.get('error')=='state, pixels or frame status differs':
        rec['category']='wrong_behavior'
    else:
        rec['category']='runtime_fault'
    return rec

def evaluate(engine,rows,*,arm,max_tokens,batch_size,constrained,temperature,seed,hidden,outfile):
    records=[]
    outfile.parent.mkdir(parents=True,exist_ok=True)
    with outfile.open('x') as log:
        for i in range(0,len(rows),batch_size):
            batch=rows[i:i+batch_size]
            results=engine.generate([r['prompt'] for r in batch],max_tokens,constrained=constrained,
                                    temperature=temperature,top_k=20 if temperature else 0,seed=seed+i)
            for row,output in zip(batch,results,strict=True):
                rec={k:row[k] for k in ('id','family','split','template','prompt')}
                rec.update(output,**execute(row,output,arm,hidden=hidden),arm=arm,grammar=(constrained and arm=='native'))
                rec['prompt_to_image_s']=rec['generation_s']+rec['construction_ns']/1e9 if rec['encoded'] else None
                log.write(json.dumps(rec,separators=(',',':'))+'\n')
                records.append(rec)
            log.flush()
            print(outfile.stem,i+len(batch),len(rows),'functional',sum(r['functional_pass'] for r in records),flush=True)
    return records

def summarize(records):
    results={}
    for split in ('all',*SPLITS):
        arr=[r for r in records if r['split']==split or split=='all']
        if not arr:
            continue
        lat=[r['prompt_to_image_s'] for r in arr if r['encoded']]
        results[split]=dict(n=len(arr),encoded=sum(r['encoded'] for r in arr),passed=sum(r['functional_pass'] for r in arr),
              valid_abi=sum(r['valid_abi'] is True for r in arr) if arr[0]['arm']=='native' else None,
              mean_passes=statistics.mean(r['passes'] for r in arr),median_generation_s=statistics.median(r['generation_s'] for r in arr),
              median_prompt_to_image_s=statistics.median(lat) if lat else None,
              reasons=dict(Counter(r['category'] for r in arr)))
    return results

def main():
    from modeling import load_for_inference
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backbone',required=True)
    p.add_argument('--arm',choices=('assembly','native'),required=True)
    p.add_argument('--adapter')
    p.add_argument('--corpus',type=Path,default=ROOT/'dataset/verified.jsonl')
    p.add_argument('--splits',nargs='+',choices=SPLITS,default=['validation'])
    p.add_argument('--limit',type=int,default=0,help='max rows per split, 0 for all')
    p.add_argument('--batch-size',type=int,default=12)
    p.add_argument('--max-tokens',type=int,default=256)
    p.add_argument('--temperature',type=float,default=0.)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--unconstrained',action='store_true')
    p.add_argument('--chat-baseline',action='store_true',help='use the unmodified coding model with its published chat template')
    p.add_argument('--training-tapes',action='store_true')
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    engine=load_for_inference(a.backbone,a.adapter,a.arm)
    if a.chat_baseline:
        if a.arm!='assembly' or a.adapter:
            p.error('--chat-baseline requires unmodified assembly inference')
        from calibration import SYSTEM
        engine.prompt_ids=lambda prompt: engine.tokenizer.apply_chat_template(
            [{'role':'system','content':SYSTEM},{'role':'user','content':prompt}],
            tokenize=True,add_generation_prompt=True,return_dict=False)
    all_rows=read_corpus(a.corpus)
    rows=[row for s in a.splits for row in panel(all_rows,s,a.limit)]
    if not rows:
        raise ValueError('empty evaluation cohort')
    rec=evaluate(engine,rows,arm=a.arm,max_tokens=a.max_tokens,batch_size=a.batch_size,constrained=not a.unconstrained,
                 temperature=a.temperature,seed=a.seed,hidden=not a.training_tapes,outfile=a.out)
    a.out.with_suffix('.summary.json').write_text(json.dumps(summarize(rec),indent=2)+'\n')
if __name__=='__main__':
    main()
