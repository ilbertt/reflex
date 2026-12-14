"""Compare two complete v16 evidence trees. Does not launch inference or build."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

from experiments.native_modality_v15.replay import canonical, compare, omit_clocks
from experiments.native_modality_v15.study.report import summarize
from experiments.native_modality_v15.study.run import ARMS
from .oracle import GOALS


def require(condition,name):
    if not condition:
        raise ValueError(name)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def valid_hash(value):
    return isinstance(value,str) and re.fullmatch('[a-f0-9]{64}',value)


def no_time(x):
    if isinstance(x,list):return [no_time(v) for v in x]
    if isinstance(x,dict):
        return {k:no_time(v) for k,v in x.items()
                if k not in ('ms','seconds','jobs_per_s','steps_per_s','throughput')
                and not k.endswith(('_ms','_ns','_us','_seconds'))}
    return x


def verify_legacy(base,load):
    trials=load('legacy/study/trials')
    metrics=load('legacy/study/metrics')
    compare('legacy trials per arm',{a:16 for a in ARMS},
            {k:len(v['rows']) for k,v in trials['sessions'].items()})
    require(len(trials['acquisition'])==3,'legacy acquisition')
    compare('legacy summary recomputation',metrics,summarize(trials))
    product=load('legacy/demos/product')
    blobs={}
    for name in ('expenses','garden'):
        path=base/'legacy/demos'/(name+'.bin')
        b=path.read_bytes()
        require(bool(b),'legacy '+name+' empty')
        blobs[name]=dict(bytes=len(b),sha256=sha(b))
        key='restored_work' if name=='expenses' else 'after_restore'
        require(product[name][key]['forwards']==0,'legacy recovered inference')
    # Both absolute timings and graph capture modes can vary.
    product['expenses'].pop('boots')
    for scenario in product.values():
        scenario.pop('captured_frames',None)
    return dict(trials=omit_clocks(trials),metrics=omit_clocks(metrics),
                product=no_time(product),checkpoints=blobs)


def verify_score(data):
    ids=[(item['id'],i) for item in GOALS for i in range(2)]
    rows=data['rows']
    require([(r['goal'],r['wording']) for r in rows]==ids,'diagnostic order')
    count=Counter()
    for r in rows:
        key=r['status'].split(':')[0]
        require(key in ('wrong','correct','unsupported','runtime_error'),'diagnostic status')
        require(0<=r['passed']<=64 and (r['passed']==64)==(key=='correct'),'case count')
        count[key]+=1
    for k in ('correct','wrong','unsupported','runtime_error'):
        require(count[k]==data[k if k!='runtime_error' else 'runtime_errors'],'summary '+k)
    return no_time(data)


def verify_crash(report):
    require(report['staging']==['append','edit','draft','install'],'staging cases')
    require(len(report['rollback'])==4 and len(report['corruption'])==2,'storage recovery')
    require(len(report['boots'])==25 and report['forced_terminations']==13,'crash coverage')
    require(len(report['commits_ms'])==3 and len(report['read_ms'])==4,'disk operations')
    require([r['phase'] for r in report['cuts']]==[1,2,3,4,5],'injection phases')
    for cut in report['cuts']:
        phase,gen=cut['phase'],cut['generation']
        require(gen in ({1} if phase<=3 else {1,2} if phase==4 else {2}),'generation')
        boot,=[b for b in report['boots'] if b['name']==f'cut-{phase}-cold']
        require(boot['disk'][:3]==[1,gen,0],'cold boot generation')
        if phase==4:
            # Publication was issued without a completed durability barrier.
            boot['disk'][1]=cut['generation']='old_or_new'
    return no_time(report)


def verify_schedule(report):
    conditions=report['conditions']
    require([item['requested'] for item in conditions]==[None,1,2,0],'scheduler arms')
    for row in conditions:
        p=row['actual']
        require(p in (0,1,2) and row['counts']==[[2400,2400],[3600,1200],[1200,3600]][p],
                'weighted scheduling')
    latency=report['latency']
    require(latency['paused']['n']==latency['backlogged']['n']==20,'latency samples')
    active=latency.pop('completed')
    require(len(active)==2 and min(active)>0 and latency['extra_forwards']==0,'background')
    iso=report['isolation']
    require(iso.pop('cancelled')>0 and iso['extra_forwards']==0,'cancellation')
    f,s=iso['fault'],iso['survivor']
    require(f['status']==5 and f['pending']==s['status']==0,'fault isolation')
    restored=iso['recovered']['jobs']
    require([r['completed'] for r in restored]==[f['completed']+1,s['completed']],
            'recovered counts')
    require(all(r['status']==r['pending']==0 for r in restored),'recovered status')
    # Normalize away the work done during timed backlogged polling.
    for row in [f,s,*restored]:
        i=row['id']
        row['completed']-=active[i]
        if row is s:row['pending']+=active[i]
    return no_time(report)


def verify_demo(root,report):
    require([r['name'] for r in report['boots']]==['new','cold'],'demo boots')
    require([r['generation'] for r in report['commits']]==[1,2,3],'demo commits')
    require(report['boots'][1]['disk'][:3]==[1,2,0],'restart generation')
    require(len(report['reports'])==3 and len(report['tasks'])==2,'workflow installs')
    require([p['completed'] for p in report['policies']]==[[20,20],[30,10],[10,30]],'policies')
    work=report['background'].pop('steps')
    require(len(work)==2 and min(work)>0 and len(report['background']['refresh_ms'])==10,
            'concurrent progress')
    require(report['fault']['statuses']==[5,0],'demo isolation')
    frozen,restored,final=[report[k] for k in ('before_restart','recovered','post_boot')]
    for key in ('pending','completed','state','results','statuses','paused','preference'):
        compare('cold '+key,frozen[key],restored[key])
    require(restored['pending']==[9,12] and restored['paused']==1,'persisted work')
    require(final['statuses']==[0,0] and final['pending']==[0,0],'completed work')
    require([x-y for x,y in zip(final['completed'],restored['completed'])]==[10,13],
            'restart and append')
    for k in ('job_forwards','policy_forwards'):
        require(final[k]==restored[k],'post-boot inference')
    require([e['value'] for e in report['events'][-2:]]==[1445,700] and
            all(e['forwards']==0 for e in report['events'][-2:]),'post-boot reports')
    require(final['results']==[6400,4],'post-boot native tasks')
    for stage in ('appended','fault','before_restart','recovered','post_boot'):
        row=report[stage]
        row['completed']=[n-w for n,w in zip(row['completed'],work,strict=True)]
    expected=report.pop('disk_sha256')
    require(valid_hash(expected) and report['disk_bytes']==4*1024*1024,'demo disk metadata')
    disk=root/'demo/disk.raw'
    if disk.exists():require(sha(disk.read_bytes())==expected,'demo disk bytes')
    report.pop('frame_count')
    return no_time(report)


def verify_native(data,witnesses):
    grammar=data['grammar']
    compare('native witnesses',grammar['witnesses'],witnesses)
    require(set(grammar['matches'])==set(witnesses) and grammar['scans']==120,'grammar')
    count=sum(bool(n) for n in grammar['matches'].values())
    require(count==grammar['executable_goals'] and 2*count==grammar['executable_requests'],
            'grammar coverage')
    require(set(data['arms'])=={'v15','lexical','compact','small','coder'},'native methods')
    for key,methods in data['arms'].items():
        expected={'top1','guarded'}
        if key!='v15':expected.update(['top8','top8_reuse'])
        require(set(methods)==expected,'native arms '+key)
        for group in methods.values():
            require(group['n']==16 and group['correct']+group['wrong']+group['abstain']==16,
                    'native counts '+key)
            require(sum(group['correct_by_wording'])==group['correct'] and
                    group['hidden_checks']==64*(16-group['abstain']),'native cases '+key)
    for k in ('small','coder'):
        record=data['costs']['models'][k]
        require(record['request_rows']==16 and valid_hash(record['feature_sha256']),
                'frozen feature provenance')
    data.pop('timing')
    return data


def read(base):
    def load(name):
        data=json.loads((base/(name+'.json')).read_text())
        require(bool(data),'empty '+name)
        canonical(data)
        return data
    images=load('images')
    for n in ('base_sha256','archive_sha256'):
        require(valid_hash(images[n]),'image metadata '+n)
    for name in ('reflex-v16.elf','reflex-v16-uefi.img'):
        item=images['images'][name]
        require(valid_hash(item['sha256']) and item['bytes']>=item['shared_bytes']>0,name)
        if (base/name).exists():
            with (base/name).open('rb') as f:
                require(hashlib.file_digest(f,'sha256').hexdigest()==item['sha256'],name)
    abi=load('abi')
    require(abi['rounds']>0 and abi['cases']==sum(abi['tests'].values()) and
            abi['charged_rows']>0,'ABI coverage')
    for k in ('search','filtered_sum','nested_sort','byte_reverse','bad_register'):
        require(abi['tests'][k]==abi['rounds'],'ABI rounds '+k)
    witnesses=load('oracle')
    require(set(witnesses)=={g['id'] for g in GOALS},'oracle coverage')
    require(all(t['cases']==64 and 0<t['rows']<=96 and 0<t['max_steps']<=50000
                for t in witnesses.values()),'witness bounds')
    tests={}
    for name,fixture in [('fixture',True),('protection',False)]:
        check=load(name)
        require(check['fixture'] is fixture and check['checks'],'test mode')
        require(all(c['passed'] is True and c['name'] for c in check['checks']),name)
        tests[name]=check['checks']
    require(load('firmware')['reports']==[1445,700] and load('firmware')['new_generation']==4,'OVMF disk')
    return dict(images=images,abi=abi,oracle=witnesses,checks=tests,
                firmware=no_time(load('firmware')),context=load('context'),safety=load('safety'),
                native=verify_native(load('native/native'),witnesses),
                text={m:verify_score(load(m+'-score')) for m in ['small','coder']},
                legacy=verify_legacy(base,load),crash=verify_crash(load('crash/crash')),
                schedule=verify_schedule(load('schedule/schedule')),
                demo=verify_demo(base,load('demo/demo')))


def check(original,new):
    require(not original.samefile(new),'use independent evidence directories')
    a=read(original)
    b=read(new)
    for key in a:
        compare(key,a[key],b[key])
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=Path(__file__).parent,text=True).strip()
    require(bool(re.fullmatch('[a-f0-9]{40}',commit)),'Git revision')
    legacy=b['legacy']
    rows=[r for session in legacy['trials']['sessions'].values() for r in session['rows']]
    return dict(matched=True,comparison_checkout=commit,build_metadata=b['images'],
                deterministic_sections_sha256={k:sha(canonical(v).encode()) for k,v in b.items()},
                abi_cases=b['abi']['cases'],witness_goals=len(b['oracle']),
                witness_trials=sum(t['cases'] for t in b['oracle'].values()),
                checked={k:len(v) for k,v in b['checks'].items()},
                context_checks=b['context']['passed'],firmware_disk=b['firmware'],
                safety_checks=len(b['safety']),
                native_correct={k:{m:r["correct"] for m,r in v.items()} for k,v in b["native"]["arms"].items()},
                grammar_requests=b["native"]["grammar"]["executable_requests"],
                diagnostic_rescore_correct={k:v['correct'] for k,v in b['text'].items()},
                regenerated_pretrained_outputs=False,
                legacy=dict(trials=len(rows),repeats=sum('repeat' in r for r in rows),
                            checkpoints=legacy['checkpoints'],
                            correct={k:v['correct'] for k,v in legacy['metrics']['arms'].items()}),
                disk_boot_count=len(b['crash']['boots']),
                forced_terminations=b['crash']['forced_terminations'],
                restored_pending=b['demo']['recovered']['pending'],
                post_boot_results=b['demo']['post_boot']['results'],
                exclusions=['Wall, CPU and device timings, throughput and sampled frame counts',
                            'Backlogged work per timed interval and derived completion and cancellation counts',
                            'Disk digest across runs because completed work is saved',
                            'Unflushed phase 4 may recover old or new valid generation',
                            'Raw logs and pixels. Fixture and protection checks compared by verdict and name'])


if __name__=='__main__':
    if not __debug__:sys.exit('Enable assertions')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('old',type=Path)
    parser.add_argument('new',type=Path)
    opts=parser.parse_args()
    print(canonical(check(opts.old,opts.new)))
