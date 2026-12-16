"""Derive offline replay exclusively from accepted synthetic browser decisions."""
import json
from pathlib import Path
import sys
from .evaluate import write


def export(root,dest):
    attempts=json.loads((root/'trace.json').read_text())
    first,calc,interrupted,policy=attempts
    assert 'interrupt_ms' in interrupted and 'committed' not in interrupted
    assert all(t['committed']['revision'] for t in (first,calc,policy))
    assert policy['committed']['result']==1450 and policy['committed']['event']==1
    result=[]
    for a in attempts:
        if a is calc:
            result.extend(dict(append=row) for row in a['before']['rows'])
        result.append(dict(select=a['before']['selected']))
        result.append(dict(request=a['request'],actions=a['actions'],abort=a is interrupted))
    result.append(dict(disconnect=True))
    write(dest,result)


if __name__=='__main__':
    export(*map(Path,sys.argv[1:]))
