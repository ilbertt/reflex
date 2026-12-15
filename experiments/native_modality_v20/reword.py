"""Second development-only distribution after perfect in-template fit."""
import sys
from pathlib import Path
from .prepare import redacted
from ..native_modality_v19.judge import read,save


def alternate(v):
    start,stop,gate,term,join,side,post,save_result=v
    a=('0','the stored number','1')[start]
    lines=[f'Begin with {a} as the running value. Read the list from left to right.']
    if stop:
        condition=('','is zero','is below zero','equals the stored number')[stop]
        lines.append('End the scan when an entry '+condition+', excluding that entry.')
    if gate:
        condition=('','greater than zero','below zero','equal to the stored number','different from zero')[gate]
        lines.append('Only use entries '+condition+'.')
    y=('the entry','one','its position in the full list (starting at zero)',
       'the entry squared','the difference (entry minus stored number)')[term]
    lines.append(('Increase the running value by ','Decrease the running value by ',
                  'Scale the running value by ')[join]+y+' for each included entry.')
    if side:
        lines.append(('','Add together all running values just after each update, then add that sum to the final value.',
                      'Add the number of included entries to the final value.')[side])
    if post:
        lines.append(('','Convert the final value to its magnitude.',
                      'Multiply the final value by itself.',
                      'Use the larger of that value and the stored number.')[post])
    lines.append('Return this and store it.' if save_result else 'Report it and leave storage alone.')
    return ' '.join(lines)


def main(source,out):
    dev=read(source)
    for r in dev:
        r['request']=alternate(r['v'])
    assert len(set(r['request'] for r in dev))==len(dev)==192
    (out/'train').mkdir(parents=True)
    save(out/'train/dev.json',dev)
    save(out/'paraphrases.json',redacted(dev))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
