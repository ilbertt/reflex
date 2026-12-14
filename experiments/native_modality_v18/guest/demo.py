"""Fresh graphical inference and direct disk reboot. No recorded action input."""
from contextlib import contextmanager
import gzip
import hashlib
import json
from pathlib import Path
import random
import sys
import tempfile

from experiments.native_modality_v14.machine.transport import Terminal
from experiments.native_modality_v14.study.guest import ok, one, select
from experiments.native_modality_v15.machine.graphics import graphical
from experiments.native_modality_v16.storage.disk import attach, create
from experiments.native_modality_v17.guest.demo import keys, num, state
from experiments.native_modality_v17.corpus.build import engines
from reflex.graph import lower


def zeros(xs):
    return xs.count(0)


def negative(xs):
    return sum(x < 0 for x in xs)


def credits(xs):
    return sum(x for x in xs if x > 0)


DIALOGUES = {
    'primary': [('Count the zero entries in the column', zeros),
                ('Count the negative entries in the column', negative)],
    'seen': [('Count how many values in xs are negative.', negative),
             ('Total only the positive entries in xs, counting repeats.', credits)]
}


def assess(actions, rows, goal, execute):
    """Only invoked after the guest's decision. Never return graph actions to it."""
    host = lower(actions)
    rng = random.Random(18019)
    examples = [[], [0], [-1], [1], [0,0,1,-1], [-(2**31),2**31-1]]
    examples += [[rng.randint(-5,5) for _ in range(n)] for n in range(65)]
    correct = 0
    for xs in examples:
        record = execute(rows, xs, 0)[:4]
        assert execute(host, xs, 0)[:4] == record
        correct += record == (0, goal(xs), 0, xs)
    return dict(correct=correct, cases=len(examples), passed=correct == len(examples))


def trial(elf, dest, prompts, execute):
    dest.mkdir(parents=True, exist_ok=False)
    disk = create(dest/'disk.raw')
    data = dict(attempts=[], frames=[], boot_ms=[])
    records = [[6,13,1], [-2,14,0], [4,15,1], [0,16,0], [0,17,0]]

    @contextmanager
    def session(name):
        with tempfile.TemporaryDirectory() as work:
            t = attach(Terminal(elf, timeout=45), disk)
            with graphical(t, work, recording=dest/'frames') as guest:
                try:
                    data['boot_ms'].append(t.boot_ns/1e6)
                    yield guest
                finally:
                    with gzip.open(dest/(name+'.json.gz'), 'wt') as f:
                        json.dump(t.transcript, f)
                    for item in t.transcript:
                        if item['direction'] != 'guest':
                            assert not item['line'].startswith(('/restore','/block ','/save',
                                '/load ','/program ','/task ','/plan ','/oracle '))

    def shot(t, label):
        name = f"{len(data['frames']):02}-{label}.ppm"
        t.shot(dest/name)
        data['frames'].append(name)

    def verify(t):
        assert select(ok(t, '/export 0'), 'ENTRY') == records

    def append(t, row):
        before, scheduler = state(t)
        keys(t, '/row 0 '+num(row))
        records.append(row)
        verify(t)
        if before[1]:
            ok(t, '/batch 1')
        after, now = state(t)
        assert not after[3] and now[2:4] == scheduler[2:4]
        return after

    def persist(t, gen):
        lines, _ = keys(t, '/persist')
        status = one(lines, 'DISK16')
        assert status[:3] == [1,gen,0] and not status[4], status

    def request(t, index):
        prompt, goal = prompts[index]
        before, scheduler = state(t)
        out, result = keys(t, '/graph 0 0 '+prompt, None)
        job, col, n, size, decoder, invalid, queries = one(out, 'NATIVE18')
        actions, rows = select(out,'ACTION18'), select(out,'ROW18')
        assert job == col == 0 and queries == scheduler[3] + 1 and len(actions) == n
        assert state(t)[0] == before
        shot(t, 'proposal'+str(index))
        rc = None
        if not result:
            assert decoder == invalid == 0 and len(rows) == size
            answer, rc = keys(t, '/admit '+str(goal([2,-3,4,0])), None)
            assert bool(select(answer, 'ACTIVE16')) == (rc == 0)
        else:
            assert result == 7 and invalid and not rows
        after, current = state(t)
        assert current[3] == queries
        if rc != 0:
            assert before == after
        verify(t)
        expected = goal([r[0] for r in records])
        checks = assess(actions, rows, goal, execute) if rows else None
        data['attempts'].append(dict(prompt=prompt, actions=actions, rows=rows,
            decoder_status=decoder, validation_status=invalid, admission_status=rc,
            inferred_ms=one(out,'INFER18')[0]/t.cycles_per_ms,
            validation_ms=one(out,'VALIDATE18')[0]/t.cycles_per_ms,
            checks=checks, actual=after, expected=expected,
            correct=rc == 0 and after[5:8] == [0,expected,0] and checks['passed']))
        shot(t, 'decision'+str(index))

    with session('fresh') as t:
        assert not state(t)[0][1]
        shot(t, 'empty')
        ok(t, '/pause')
        keys(t, '/table 0 1 1 4')
        for row in records:
            keys(t, '/row 0 '+num(row))
        request(t, 0)
        before = append(t, [-5,18,1])
        data['append'] = before
        first = prompts[0][1]([r[0] for r in records])
        persist(t, 1)
        request(t, 1)
        current = state(t)[0]
        persist(t, 2)
        shot(t, 'committed')
        t.process.kill()
        t.process.wait(timeout=10)
    with session('cold') as t:
        assert one(ok(t, '/disk'), 'DISK16')[:3] == [1,2,0]
        assert state(t)[0] == current
        verify(t)
        shot(t, 'restored')
        ok(t, '/previous')
        assert state(t)[0] == before
        verify(t)
        ok(t, '/recover')
        assert state(t)[0] == current
        verify(t)
        data['restored'] = current
        data['rollback'] = True
        post = append(t, [-3 if prompts[1][1] is negative else 3,19,1])
        data['post_boot'] = post
        data['restored_forwards'] = state(t)[1][3]
        assert data['restored_forwards'] == 0
        shot(t, 'post-boot')
        persist(t, 3)
    second = prompts[1][1]([r[0] for r in records])
    data['workflow_correct'] = (all(a['correct'] for a in data['attempts']) and
        before[5:8] == [0,first,0] and post[5:8] == [0,second,0])
    data['disk_sha256'] = hashlib.sha256(disk.read_bytes()).hexdigest()
    data['frame_count'] = len(list((dest/'frames').glob('*.ppm')))
    return data


def main(elf, out):
    if not __debug__:
        raise SystemExit('enable assertions')
    report = {}
    with tempfile.TemporaryDirectory() as tmp:
        execute = engines(Path(tmp))[0]
        for name, prompts in DIALOGUES.items():
            report[name] = trial(elf, out/name, prompts, execute)
            (out/'guest-demo.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
            print(name, report[name]['workflow_correct'], flush=True)


if __name__ == '__main__':
    main(*map(Path,sys.argv[1:]))
