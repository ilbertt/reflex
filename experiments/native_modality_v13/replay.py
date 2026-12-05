"""Public evidence restoration and transport comparisons for the v13 replay."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path


def load(path):
    with (gzip.open(path, 'rt') if path.suffix=='.gz' else path.open()) as f:
        return json.load(f)


def save(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')


def freeze(folder):
    for manifest in ('PRIMARY.sha256','FROZEN.sha256'):
        for line in (folder/manifest).read_text().splitlines():
            sha,name=line.split()
            assert Path(name).name==name
            assert hashlib.sha256((folder/name).read_bytes()).hexdigest()==sha,name


def wire(events):
    out=[]
    for e in events:
        line=e['line'];words=line.split()
        if not words:continue
        tag=words[0]
        if e['direction']=='guest':
            if tag.endswith('_TICKS') or tag in ('TOTAL','EXEC','PROFILE','TIMING'):continue
            if tag=='REFLEX13' and 'READY' in words:line='REFLEX13 READY'
        out.append((e['direction'],line))
    return out


def budget(record):
    if record.get('setup_failed'):return dict(setup_failed=True)
    serial=record['serial']
    def receipt(tag):
        rows=[e['line'].split()[1:] for e in serial if e['direction']=='guest' and e['line'].startswith(tag+' ')]
        assert len(rows)==1,(record['id'],tag,len(rows))
        return list(map(int,rows[0]))
    used,cap,ms,expired=receipt('BUDGET_WORK')
    active,=receipt('ACTIVE_TICKS');over,=receipt('OVERSHOOT_TICKS')
    chosen=record['tx']['selected'];assert 0<=used<=cap and len(record['tx']['questions'])<=3
    assert over==(max(0,active-ms*record['tsc_per_ms']) if ms else 0)
    if chosen:
        assert not expired and not over and any(e['line'].startswith('INSTALL ') for e in serial)
    return dict(selected=chosen,correct=bool(chosen and record['score']['exact']),expired=expired,
                executions=used,active_ms=active/record['tsc_per_ms'],overshoot_ms=over/record['tsc_per_ms'])


def compare_study(old,new,dest):
    old_names={p.relative_to(old) for pattern in ('exec-*/*.json.gz','wall-*/*.json.gz') for p in old.glob(pattern)}
    new_names={p.relative_to(new) for pattern in ('exec-*/*.json.gz','wall-*/*.json.gz') for p in new.glob(pattern)}
    assert old_names and old_names==new_names,sorted((old_names^new_names))[:12]
    exe=0;walls=[]
    for name in sorted(old_names):
        a,b=load(old/name),load(new/name)
        assert a['image_sha256']==b['image_sha256'] and a['cold_boot'] and b['cold_boot'],name
        first,second=budget(a),budget(b)
        if name.parts[0].startswith('exec-'):
            for key in ('setup_failed','candidate_scores','score','cpu'):
                assert a.get(key)==b.get(key),(name,key)
            assert wire(a['serial'])==wire(b['serial']),(name,'numerical UART')
            if not a['setup_failed']:
                for key in ('waves','id','selected','questions','candidates','foundation'):
                    assert a['tx'].get(key)==b['tx'].get(key),(name,key)
            exe+=1
        else:
            walls.append(dict(request=str(name),published=first,fresh=second,
                              selection_changed=first.get('selected')!=second.get('selected'),
                              outcome_changed=first.get('correct')!=second.get('correct')))
    save(dest,dict(exact_execution_budget_transactions=exe,wall_pairs=len(walls),
                   wall_selections_changed=sum(r['selection_changed'] for r in walls),
                   wall_correctness_changes=sum(r['outcome_changed'] for r in walls),timed=walls))


def compare_machine(old,new):
    for name in ('sealed-direct.json','sealed-uefi.json','fixture.json','protection.json','checkpoint.json','latency.json'):
        if not (new/name).exists():continue
        a,b=load(old/name),load(new/name)
        if name.startswith('sealed-'):
            for key in ('steps','completed','reuse','image_sha256'):assert a[key]==b[key],(name,key)
        elif name=='checkpoint.json':
            assert b['before_pid']!=b['after_pid'] and b['completed']
            for key in ('snapshot','recovered','new_event'):assert a[key]==b[key],(name,key)
        elif name=='latency.json':
            assert b['inference_during_65_calls']==0
            for key in ('guest_runtime_us','host_transaction_us'):
                s=b[key];assert s['n']==64 and 0<s['min']<=s['median']<=s['p95']<=s['max']
        else:
            assert a['checks']==b['checks'],name
    if (new/'lifetime-summary.json').exists():
        a,b=[load(p/'lifetime-summary.json')['arms'] for p in (old,new)]
        assert set(a)==set(b) and len(a)==6
        for arm in a:
            assert a[arm]['final_detail']==b[arm]['final_detail'],arm
            for label,stage in a[arm]['stages'].items():
                for key in stage:
                    if key not in ('active_ms','host_seconds'):assert stage[key]==b[arm]['stages'][label][key],(arm,label,key)


def main():
    parser=argparse.ArgumentParser(description=__doc__);subs=parser.add_subparsers(dest='action',required=True)
    sub=subs.add_parser('q8')
    for key in ('base','quant','layout'):sub.add_argument(key,type=Path)
    sub=subs.add_parser('freeze');sub.add_argument('folder',type=Path)
    for name in ('same','study','machine','guidance'):
        sub=subs.add_parser(name);sub.add_argument('old',type=Path);sub.add_argument('new',type=Path)
        if name=='study':sub.add_argument('out',type=Path)
    a=parser.parse_args()
    if a.action=='q8':
        from experiments.native_modality_v12.assets import model_files
        model_files(a.base,a.quant,a.layout)
    elif a.action=='freeze':freeze(a.folder)
    elif a.action=='study':compare_study(a.old,a.new,a.out)
    elif a.action=='machine':compare_machine(a.old,a.new)
    elif a.action=='guidance':
        from .guidance.readout import analyze
        from experiments.native_modality_v12.study.panel import cases
        from experiments.native_modality_v12.study.verifier import Judge
        case=next(c for c in cases() if c['id']=='04.primary')
        assert analyze(load(a.old)['serial'],Judge(case))==load(a.new)
    else:assert load(a.old)==load(a.new),(a.old,a.new)

if __name__=='__main__':main()
