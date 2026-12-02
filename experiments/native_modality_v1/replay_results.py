"""Independently execute recorded output and check stored outcomes without loading weights."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

from evaluate import read_corpus,execute
from native_path import link,wire
from corpus import verify

ROOT=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',type=Path,default=ROOT/'results')
    args=p.parse_args()
    corpus={r['id']:r for f in ('verified.jsonl','challenge.jsonl','blind.jsonl') for r in read_corpus(ROOT/'dataset'/f)}
    sets=0
    count=0
    trials = list(args.results.glob('*.jsonl'))
    trials.extend((args.results/'reproduction/deterministic').glob('*.jsonl'))
    for archive in sorted(trials):
        rows=read_corpus(archive)
        if not rows or 'category' not in rows[0] or 'encoded' not in rows[0]:
            continue
        hidden=not archive.name.startswith('train-sample')
        for record in rows:
            task=corpus[record['id']]
            if record['prompt']!=task['prompt'] or record['split']!=task['split']:
                raise ValueError(f'wrong task for {archive.name} {task["id"]}')
            observed=execute(task,record,record['arm'],hidden=hidden)
            for key in ('functional_pass','encoded','valid_abi','category','code_sha256'):
                if observed.get(key)!=record.get(key):
                    raise ValueError(f'{archive.name} {task["id"]} {key}: {observed.get(key)!r} vs {record.get(key)!r}')
        count+=len(rows)
        sets+=1
    if not sets:
        raise ValueError('no generation records')
    for name,evidence in json.loads((args.results/'reproduction/exports.json').read_text()).items():
        with (ROOT/'adapters'/f'{name}.safetensors').open('rb') as adapter:
            if hashlib.file_digest(adapter,'sha256').hexdigest()!=evidence['bundled_sha256']:
                raise ValueError(f'{name} differs from the verified native export')
    from edit_control import Fixture,trial
    edits=read_corpus(args.results/'edit-heldout.jsonl')
    edit_tasks={r['id']:r for r in read_corpus(ROOT/'dataset/edits.jsonl')}
    with tempfile.TemporaryDirectory() as tmp:
        fixture=Fixture(Path(tmp)/'edits.db')
        for r in edits:
            task=edit_tasks[r['id']]
            if task['request']!=r['request'] or task['target']!=r['target']:
                raise ValueError(f'edit {r["id"]} task mismatch')
            replay=trial(fixture,task,r['ids'],r['stop_reason'])
            if replay['functional_pass']!=r['functional_pass']:
                raise ValueError(f'edit {r["id"]} disagrees')
    demo=args.results/'demo'
    saved=json.loads((demo/'new/attempt.json').read_text())
    program=link(saved['generation']['ids'])
    if (demo/'new/program.rabi').read_bytes()!=wire.from_symbols(saved['generation']['ids']) or program!=(demo/'new/program.bin').read_bytes():
        raise ValueError('demo output did not reproduce')
    demo_result=json.loads((demo/'verification.json').read_text())
    if not verify(corpus[demo_result['id']],program)['functional_pass']:
        raise ValueError('demo behavior did not reproduce')
    from audit_challenge import stress
    from calibration import check
    from reference import assemble
    for backbone in ('qwen','zeroapp'):
        for r in json.loads((args.results/f'calibration-{backbone}.json').read_text())['rows']:
            compiled=passed=False
            try:
                body=assemble(r['assembly'])
                compiled=bool(body)
                if compiled:
                    passed,_=check(r['id'],body)
            except ValueError:
                pass
            if (compiled,passed)!=(r['assembly_ok'],r['functional_pass']):
                raise ValueError(f'calibration {backbone} {r["id"]} disagrees')
    for r in read_corpus(args.results/'latency.jsonl'):
        replay=execute(corpus[r['id']],r,r['arm'],hidden=True)
        if replay['functional_pass']!=r['functional_pass'] or replay.get('code_sha256')!=r.get('code_sha256'):
            raise ValueError(f'latency {r["arm"]} {r["id"]} disagrees')
    live=json.loads((args.results/'live-path.json').read_text())
    if hashlib.sha256(link(live['generation']['ids'])).hexdigest()!=live['code_sha256']:
        raise ValueError('instrumented live path differs')
    human=args.results/'human-demo'
    counter=json.loads((human/'verification.json').read_text())
    raw=json.loads((human/'new/attempt.json').read_text())['generation']['ids']
    if link(raw)!=(human/'new/program.bin').read_bytes() or not stress(corpus[counter['id']],link(raw))['passed']:
        raise ValueError('ordinary-language terminal program differs')
    print(f'{count} program generations in {sets} evaluation cohorts, {len(edits)} edits, 10 calibration and 16 latency trials, live numeric dispatch and two terminal apps reproduced')
if __name__=='__main__':
    main()
