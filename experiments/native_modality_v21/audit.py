from pathlib import Path
from ..native_modality_v19.judge import read,save
from .judge import audit
from .corpus import identify,normalized,key
from .generator_layout import relabel,commute
from ..native_modality_v17.corpus.build import engines
from reflex.graph import lower
import tempfile
import sys


def check(bank,sealed,out):
    host=read(sealed/'private.json')
    guest=read(sealed/'guest.json')
    rows=host+guest+[r['setup'] for r in guest if 'setup' in r]
    assert len(rows)==74
    excluded=read(sealed.parent/'blocklist.json')
    design=read(bank/'design.json')
    result={}
    with tempfile.TemporaryDirectory() as tmp:
        vm=engines(Path(tmp))[0]
        for name in ('wide','narrow','dev'):
            training=read(bank/(name+'.json'))
            for r in training:
                assert all(v not in excluded.get(k,[]) for k,v in r['fingerprints'].items())
            hits=audit(training,rows)
            assert not hits['exact'] and not hits['wording']
            for t in host:
                for group,field in [('BCD','canonical'),('C','topology'),('D','family')]:
                    assert t['cohort'] not in group or t['id'] not in hits[field]
            checks=changed=0
            for r in training:
                a=r['actions']
                b=relabel(a)
                assert identify(a)==identify(b)
                code=lower(a)
                for g in (b,commute(a)):
                    changed+=int(g!=a)
                    other=lower(g)
                    for xs,s,_,_ in r['public']+r['checks']:
                        assert vm(code,xs,s)[:4]==vm(other,xs,s)[:4]
                        checks+=1
            result[name]=dict(overlap=hits,layouts_changed=changed,layout_checks=checks)
            print(name,'verified',len(training),checks,flush=True)
    for n in (1000,4000):
        high,low=[design[group+str(n)] for group in ('wide','narrow')]
        assert high['families']==low['families']
        assert high['distinct']['flow']>low['distinct']['flow']
    save(out,result)


if __name__=='__main__':
    check(*map(Path,sys.argv[1:]))
