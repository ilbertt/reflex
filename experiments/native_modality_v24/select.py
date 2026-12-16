"""Development only. Lock the decoder, exact code and panel commitments."""
import hashlib
import json
from pathlib import Path
import sys
from .service import MODELS


def select(root):
    package=Path(__file__).parent
    scores={}
    for arm in ('adapt7','adapt14'):
        rows=[json.loads(path.read_bytes()) for path in sorted((root/arm).glob('case-*/record.json'))]
        assert len(rows)==2
        info=json.loads((root/arm/'metrics.json').read_bytes())
        assert info['panel_sha256']==hashlib.sha256((package/'development.json').read_bytes()).hexdigest()
        scores[arm]=[sum(t['success'] for row in rows for t in row['turns']),
                     -sum('error' in t or 'timeout' in t for row in rows for t in row['attempts']),
                     -info['timing']['complete_ms']['median']]
    model=max(scores,key=scores.get)[5:]+'b'
    return dict(model=model,weights=MODELS[model],development=scores,
        digests={k:hashlib.sha256((package/k).read_bytes()).hexdigest() for k in (
            'panel/frozen.json','controller.py','session.py','provider.py','service.py','wire.py',
            'evaluate.py','oracle.py','guest/live_core.h')})


if __name__=='__main__':
    root=Path(sys.argv[1])
    decision=select(root)
    print(decision)
    (root/'selection.json').write_text(json.dumps(decision,sort_keys=True,indent=2)+'\n')
