"""Secondary diagnostics on the sealed tasks, run only after the public lock."""
from collections import Counter
from pathlib import Path
import sys
import tempfile
from .evaluate import cluster_delta
from .interventions import audit
from ..native_modality_v17.corpus.build import engines
from ..native_modality_v19.judge import read,save
from ..native_modality_v21.judge import _one


def report(root,private,training,primary,stock):
    rows=read(private)
    data=read(root/'outcomes.json')
    internal=read(root/'direct/diagnostics.json')
    translation=read(root/'translate/diagnostics.json')
    spec=read(root/'spec/diagnostics.json')
    requirements={r['id']:r['spec'] for r in read(root/'privileged.json')}
    drafts=read(root/'direct-w2.json')
    assert set(drafts)==set(requirements)=={r['id'] for r in rows}
    matrix={f'{bits:04b}':0 for bits in range(16)}
    outcomes={}
    teacher=Counter()
    with tempfile.TemporaryDirectory() as folder:
        vm=engines(Path(folder))[0]
        for r in rows:
            i=r['id']
            def ok(c):
                return _one(vm,c,r['public']+r['hidden'])[0]
            fields=internal[i]['teacher']
            for label in ('op','fields'):
                teacher[label+'_match']+=fields[label][0]
                teacher[label+'_total']+=fields[label][1]
            got=drafts[i]['intent']
            matches=sum(a==b for a,b in zip(got,requirements[i],strict=True))
            conventional=data[stock+'-w2'][i]['first']
            direct=data[primary+'-w2'][i]['first']
            assert direct==ok(drafts[i])
            translated=ok(translation[i]['translation'])
            corrected=data['repair-learned'][i]['first']
            feedback=direct or corrected
            flags=(conventional,translated,direct,feedback)
            matrix[''.join(str(int(v)) for v in flags)]+=1
            outcomes[i]=dict(cohort=r['cohort'],text=conventional,translation=translated,direct=direct,
                  feedback=feedback,corrected=corrected,semantic_fields=matches,intent=matches==16,
                  spec=ok(spec[i]['spec']),plan=ok(internal[i]['plan']),
                  bindings=ok(internal[i]['bindings']),witness=ok(dict(actions=r['actions'])))
    index={r['id']:r for r in read(training/'records.json')}
    train=[index[i] for i in read(training/'broad.json')[:4000]]
    successes=[dict(r,actions=drafts[r['id']]['actions']) for r in rows if outcomes[r['id']]['direct']]
    duplicates=audit(train,successes)
    for r in successes:
        i=r['id']
        outcomes[i]['memory']=duplicates[i]
        outcomes[i]['retrieved']=data['control-retrieval-w2'][i]['first']
    counts={k:sum(t[k] for t in outcomes.values()) for k in ('text','translation','direct','feedback',
            'semantic_fields','intent','spec','plan','bindings','witness')}
    assert counts['witness']==len(rows)==64
    save(root/'transfer.json',dict(order=['text','translation','direct','feedback'],contingency=matrix,
                                  tasks=outcomes,counts=counts,teacher=teacher))
    print(counts,matrix)


if __name__=='__main__':
    report(*map(Path,sys.argv[1:4]),*sys.argv[4:])
