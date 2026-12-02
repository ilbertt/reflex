"""Summarize measured trials. Preserve denominators, split identity and paired outcomes."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics

from evaluate import read_corpus,summarize

def doc(path):
    return json.loads(path.read_text())
def paired(a,b):
    if [r['id'] for r in a]!=[r['id'] for r in b]:
        raise ValueError('paired comparison requires identical ordered task IDs')
    output={}
    for split in ('all','validation','test','held_out_family'):
        cohort=[(x,y) for x,y in zip(a,b) if x['split']==split or split=='all']
        if not cohort:continue
        joint=[(x,y) for x,y in cohort if x['functional_pass'] and y['functional_pass']]
        output[split]=dict(n=len(cohort),both=len(joint),
              assembly_only=sum(x['functional_pass'] and not y['functional_pass'] for x,y in cohort),
              native_only=sum(y['functional_pass'] and not x['functional_pass'] for x,y in cohort),
              neither=sum(not x['functional_pass'] and not y['functional_pass'] for x,y in cohort),
              assembly_generated_ids=sum(len(x['ids']) for x,y in cohort),native_generated_ids=sum(len(y['ids']) for x,y in cohort),
              joint_success_mean_passes={k:statistics.mean(row[i]['passes'] for row in joint) if joint else None
                  for i,k in enumerate(['assembly','native'])})
    return output
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
    args=p.parse_args()
    root=args.root
    result=root/'results'
    cases=read_corpus(root/'dataset/verified.jsonl')
    originals={r['code_sha256'] for r in cases if r['split']=='train'}
    means={}
    generated={}
    for f in sorted(result.glob('*.jsonl')):
        rows=read_corpus(f)
        if not rows or 'category' not in rows[0] or 'encoded' not in rows[0]:
            continue
        generated[f.stem]=rows
        means[f.stem]=summarize(rows)
    primary=generated['step400-native']
    novel=[r for r in primary if r['split']=='test' and r['functional_pass'] and r['code_sha256'] not in originals]
    info=dict(schema=1,calibration={k:{field:doc(result/f'calibration-{k}.json')[field]
                  for field in ('parameters','successful','assembled','peak_vram','batch_wall_s')} for k in ('qwen','zeroapp')},
        corpus=doc(root/'dataset/audit.json'),expansion=doc(root/'dataset/expansion_audit.json'),conditions=means,
        step400_paired=paired(generated['step400-assembly'],primary),
        systematic_successes_with_images_absent_from_training=[r['id'] for r in novel],
        per_family={arm:{fam:dict(attempts=sum(r['family']==fam for r in rows),
                     passes=sum(r['family']==fam and r['functional_pass'] for r in rows)) for fam in sorted({r['family'] for r in rows})}
                     for arm,rows in [('assembly',generated['step400-assembly']),('native',primary)]})
    if 'expanded-native' in generated and 'expanded-assembly' in generated:
        info['expanded_paired']=paired(generated['expanded-assembly'],generated['expanded-native'])
    observed=[]
    for f in sorted((result/'training').glob('*.json')):
        data=doc(f)
        if 'history' not in data:continue
        history=[r for r in data['history'] if r['step']>data['resume_step']]
        token_count=sum(r['target_tokens'] for r in history)
        observed.append(dict(run=f.stem,steps=len(history),start=data['resume_step'],end=data['steps'],
             examples_per_step=data['batch_size'],target_tokens=token_count,target_tokens_per_s=token_count/data['training_s'],
             seconds=data['training_s'],peak_cuda_bytes=data['peak_cuda_bytes'],first_loss=history[0]['loss'],
             final_loss=history[-1]['loss'],trainable=data['trainable_parameters'],training_rows=data['training_rows'],
             replay_rows=data['replay_rows']))
    info['training']=observed
    if (result/'latency.jsonl').exists():
        timing=read_corpus(result/'latency.jsonl')
        info['warm_solo_latency']={}
        for arm in ('assembly','native'):
            r=[x for x in timing if x['arm']==arm]
            linked=[x for x in r if x.get('prompt_to_executable_ns') is not None]
            info['warm_solo_latency'][arm]=dict(attempts=len(r),linked=len(linked),passed=sum(x['functional_pass'] for x in r),
                median_generation_ms=statistics.median(x['generation_wall_ns']/1e6 for x in r),
                median_prompt_to_executable_ms=statistics.median(x['prompt_to_executable_ns']/1e6 for x in linked),
                median_construction_ms=statistics.median(x['construction_wall_ns']/1e6 for x in linked))
    if (result/'retention.json').exists():
        info['language_retention']={name:{k:arm[k] for k in ('correct','total','ties','mean_margin')}
                                   for name,arm in doc(result/'retention.json')['arms'].items()}
    for k,path in [('edit','edit-heldout.summary.json'),('replay','feedback-replay.summary.json'),
                   ('preference','preference/preference.json'),('challenge_stress','challenge-stress.json'),
                   ('clean_pilots','reproduction/pilot-comparison.json'),('infrastructure','infrastructure.json'),
                   ('determinism','reproduction/deterministic-comparison.json'),('native_exports','reproduction/exports.json'),
                   ('live_demo','demo/verification.json'),('input_counter','human-demo/verification.json')]:
        if (result/path).exists():info[k]=doc(result/path)
    (result/'metrics.json').write_text(json.dumps(info,indent=2,sort_keys=True)+'\n')
if __name__=='__main__':
    main()
