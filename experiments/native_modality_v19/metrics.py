"""Cross-check numerical trajectories, seals and complete program scores."""
from pathlib import Path
import sys
from .audit import digest, read, check_fresh
from .judge import save
from .diagnostics import measure
from .score import indexed
from .guest.goals import PANEL
from .guest.demo import seal
from ..native_modality_v17.receipt import legacy

ROOT=Path(__file__).resolve().parent


def summarize(base,guest,out):
    out.mkdir(exist_ok=True,parents=True)
    data=read(base/'pairs.json')
    test={p['id']:p for p in data if p['split']=='test'}
    assert len(test)==48
    for name,value in read(ROOT/'results/freeze.json')['files'].items():
        assert digest(base/name)==value
    models=base/'models'
    results=read(base/'scores/summary.json')
    measure(base,out/'prefix.json')
    diagnostics=read(out/'prefix.json')
    info={}
    for arm,diag in sorted(diagnostics.items()):
        root=models/arm
        meta=read(root/'metrics.json')
        assert meta['language_calls']==meta['generate_calls']==meta['text_decodes']==0
        assert meta['steps']==400 and meta['checkpoint']=='last'
        assert meta['adapter_sha256']==digest(root/'adapter.safetensors')
        assert meta['pairs_sha256']==digest(base/'pairs.json')
        pred=indexed(read(root/'predictions.json'),test)
        correct=sum(r.get('effect',[0,0])[0] for r in pred.values())
        labeled=sum(r.get('effect',[0,0])[1] for r in pred.values())
        info[arm]=dict(parameters=meta['parameters'],train_seconds=meta['train_seconds'],
                       examples=len(meta['train_ids']),last_loss=meta['loss'][-1][1],
                       rollout_seconds=meta['rollout_seconds'],prefix=diag,effect=[correct,labeled])
    assert len(info)==14
    stock=read(models/'stock-19/predictions.json')
    assert len(stock)==56 and all(r['before']==r['after'] for r in stock)
    pilot=read(base/'pilot/pointer-19/metrics.json')
    assert pilot['greedy_exact']==4
    for row in read(base/'pilot/stock-19/predictions.json'):
        assert row['before']==row['after']
    for path in (base/'repairs',base/'fresh/repairs'):
        meta=read(path/'metrics.json')
        inference=meta['inference']
        assert inference['options_scored'] >= inference['numerical_forward_calls'] > 0
        assert meta['training']['sha256']==digest(base/'repairs/correction.safetensors')
        assert meta['reloaded']==(path.parent.name=='fresh')
    fresh=check_fresh(models,base/'fresh')
    refit=check_fresh(models,base/'refit',retrained=True)
    def numerical(rows):
        return {r['id']:[(c['actions'],c['stopped']) for c in r['candidates']] for r in rows}
    for arm in ('learned','hybrid','feedback','memory'):
        left=numerical(read(base/'repairs'/(arm+'.json')))
        right=numerical(read(base/'fresh/repairs'/(arm+'.json')))
        assert left.keys()==right.keys() and len(left)==56
        fresh[arm+'_equal']=sum(left[k]==right[k] for k in left)
    chosen=results['combined-19']
    original=read(base/'repairs/metrics.json')
    freeze=read(ROOT/'results/guest-freeze.json')
    assert freeze['sha256']==digest(models/'guest/guest.bin')
    assert freeze['protocol_sha256']==digest(ROOT/'guest/panel.json')
    live=read(guest/'live/guest-demo.json')
    assert live['seal']==seal(guest/'reflex-v19.elf')
    assert live['seal']['sha256']==freeze['sha256']
    assert [r['prompt'] for r in live['panel']]==[r['prompt'] for r in PANEL]
    assert all(r['restored_forwards']==0 for r in live['panel']+live['control'])
    assert all(r['correct'] for r in live['control'])
    safety=read(guest/'live/safety/safety.json')
    assert len(safety['cuts'])==7 and len(safety['tamper'])>=8
    assert all(safety['tamper'].values()) and safety['compatibility'][6]==13
    historical=legacy(guest/'previous/legacy')
    assert historical['context']['passed']==30
    assert read(guest/'previous/flush/flush.json')['commits']==60
    assert all(r['prior_status']==0 for r in read(guest/'previous/retention/retention.json')
               if r['version']==18)
    programs={}
    for name,stats in results.items():
        programs[name]={k:dict(first=r['first']['correct'],chosen=r['four']['correct'],
            wrong=r['four']['wrong'],abstain=r['four']['abstain'],any_of_four=r['four']['available'],
            valid=r['valid_first'],half_second=r['half_second']['correct'],two_seconds=r['two_seconds']['correct'],
            passes=r['four']['passes'],calls=r['four']['executions'],seconds=r['four']['seconds'],
            hidden_seconds=r['verification_seconds'],solved=r['solved']) for k,r in stats.items() if k!='correction'}
        if 'correction' in stats:
            programs[name]['correction']=stats['correction']
    report=dict(corpus=read(ROOT/'results/bench.json')['cohorts'],stock_unchanged=len(stock),
                pilot_exact=pilot['greedy_exact'],fresh=fresh,refit=refit,arms=info,programs=programs,
                primary_paired=chosen['C']['paired'],repair=original,
                guest=dict(successes=live['successes'],wrong=live['wrong_installs'],gate=live['gate'],
                           attempts=[{k:v for k,v in a.items() if k in (
                               'goal','hidden','correct','status','admission','restored_forwards',
                               'inference_ms','checks_ms','observations')} for a in live['panel']+live['control']],
                           cuts=len(safety['cuts']),tamper=len(safety['tamper'])),
                device=read(base/'devices.json')['compare'])
    save(out/'metrics.json',report)


if __name__=='__main__':
    summarize(*map(Path,sys.argv[1:]))
