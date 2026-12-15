"""Supplementary after lock. Perturb development language only, never fit."""
from pathlib import Path
from ..native_modality_v19.judge import read,save
import sys

def wording(prompt):
    for old,new in (('running value','accumulator'),('secondary value','second subtotal'),
          ('reading','observation'),('Initialize','Set'),('Start at','Begin with'),
          ('result','answer'),('state','saved number'),('Return','Report'),
          ('Otherwise','If that condition does not hold'),('entire list','whole sequence')):
        prompt=prompt.replace(old,new)
    return 'Please compute the following. '+prompt


if __name__=='__main__':
    path=Path(sys.argv[1])
    data=read(path/'train/dev.json')
    assert len(data)==256
    for row in data:
        row['request']=wording(row['request'])
    (path/'style').mkdir()
    save(path/'style/prompts.json',data)
