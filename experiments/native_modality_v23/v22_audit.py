"""Boat CPU replay of the archived v22 source-to-R2 condition. No model loads."""
import ast
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import random
import statistics
import sys
import tempfile

import torch

from reflex.graph import _ROLES, _SLOTS, lower
from ..native_modality_v17.corpus.build import engines
from ..native_modality_v19.judge import read, save
from ..native_modality_v20.execute import truth
from ..native_modality_v20.text_judge import body, run
from ..native_modality_v21.controller import allowed
from ..native_modality_v21.corpus import CASES, identify, key
from ..native_modality_v21.generator_compiler import compile_source
from ..native_modality_v21.generator_layout import commute, relabel
from ..native_modality_v21.judge import _one
from ..native_modality_v21.seal import digest
from ..native_modality_v22.data import ANCHORS, contract
from ..native_modality_v22.model import OFFSET, START, tapes
from ..native_modality_v22.representation import LIMIT, VOCAB, active, decode, encode

RESULTS = Path(__file__).resolve().parents[1] / 'native_modality_v22/results'
STOP = [0] * 6


def load(root):
    original = root / 'original'
    balanced = original / 'balanced'
    for line in (RESULTS / 'train.sha').read_text().splitlines():
        expected, name = line.split()
        assert sha256((balanced / name).read_bytes()).hexdigest() == expected
    stats = read(original / 'study/learning.json')['translate']['fit']
    assert stats == read(RESULTS / 'learning.json')['translate']['fit']
    assert stats['updates'] == {'translate': 512} and stats['representation'] == 'R2'
    assert stats['split'] == 'broad' and stats['pool'] == stats['seen'] == 4000
    by_id = {r['id']: r for r in read(balanced / 'train/records.json')}
    selected = read(balanced / 'train/broad.json')[:stats['pool']]
    assert len(set(selected)) == len(selected) == stats['pool']
    train = [by_id[i] for i in selected]
    # The v22 sampler consumes successive permutations, carrying tails across batches.
    rng = random.Random(stats['seed'])
    draws = stats['steps'] * stats['batch']
    order = []
    while len(order) < draws:
        order.extend(rng.sample(range(len(train)), len(train)))
    repeats = Counter(Counter(order[:draws]).values())
    assert sum(repeats.values()) == stats['seen']
    host = read(original / 'pilot/sealed/private.json')
    assert digest(host) == read(RESULTS / 'manifest.json')['sha256']['private.json']
    privileged = read(balanced / 'privileged.json')
    assert len(host) == len(privileged) == 64
    for goal, row in zip(host, privileged, strict=True):
        assert all(goal[k] == row[k] for k in ('id', 'source', 'actions', 'words'))
        assert len(goal['public']) == 6 and len(goal['hidden']) == 96
        goal['spec'] = row['spec']
    translations = read(root / 'gen/privileged/translate/diagnostics.json')
    assert translations == read(original / 'study/outcomes/translate/diagnostics.json')
    assert set(translations) == {r['id'] for r in host}
    return train, host, translations, dict(adapter=stats['sha256'], draws=draws,
                                         exposures=repeats, ordered_ids_sha256=key(selected))


def summary(values):
    return dict(min=min(values), median=statistics.median(values), max=max(values),
                mean=round(statistics.mean(values), 3))


def validate(row, tape, positions, types, mask, counts):
    """Check every reference against actual training tensors and free syntax masks."""
    acts = row['actions']
    assert len(tape) <= LIMIT
    rebuilt = decode(tape, 'R2')
    assert encode(rebuilt, 'R2') == encode(relabel(acts), 'R2') == tape
    assert lower(acts) == lower(rebuilt)
    counts['alternate_commuted_tape'] += int(encode(commute(acts), 'R2') != tape)
    previous = 29  # emit() substitutes this for START only in the syntax table
    defs = []
    for pc, raw in enumerate(tape + [STOP]):
        op = raw[0]
        assert mask[previous][op], (row['id'], pc, previous, op)
        previous = op
        counts['legal_op_targets_with_stop'] += 1
        for port, role in enumerate(_ROLES[op], 1):
            value = raw[port]
            if not active(op, port, 'R2'):
                assert not value
                continue
            assert VOCAB[value + OFFSET] == value
            counts['active_fields'] += 1
            if role in _SLOTS:
                # A pointer names a prior definition, never its future use or padding.
                assert 0 <= value < len(defs)
                producer = defs[-1-value]
                assert producer == positions[pc][value] < pc
                assert types[pc][value] in _SLOTS[role]
                counts['legal_references'] += 1
                counts['max_reference_distance'] = max(counts['max_reference_distance'], pc-producer)
        if op in (22, 23, 13, 14, 15):
            defs.clear()
        if _ROLES[op].startswith('D'):
            defs.append(pc)


def profile(vm, rows, host=False):
    lengths, lines, sizes = [], [], []
    counts, families, ops = Counter(), Counter(), Counter()
    sources = defaultdict(set)
    keys = defaultdict(set)
    assert START == 26 and OFFSET == 32 and VOCAB == tuple(range(-32, 64))
    mask = allowed(torch.arange(30).view(-1, 1, 1)).tolist()
    for start in range(0, len(rows), 64):
        group = rows[start:start+64]
        batch = [x.tolist() for x in tapes(group, 'R2', 'cpu')]
        for r, packed, live, at, kinds in zip(group, *batch, strict=True):
            tape = encode(r['actions'], 'R2')
            k = len(tape) + 1
            assert packed[:k] == tape + [STOP] and all(live[:k]) and not any(live[k:])
            validate(r, tape, at, kinds, mask, counts)
            src = r['source']
            sources[src].add(key(tape))
            families[r['family']] += 1
            ops.update(x[0] for x in tape)
            lengths.append(len(src))
            lines.append(len(src.splitlines()))
            sizes.append(len(tape))
            ast_key = ast.dump(ast.parse(src))
            features = dict(source=src, ast=ast_key, tape=key(tape), family=r['family'],
                            ops=tuple(x[0] for x in tape), **identify(r['actions']))
            for name, value in features.items():
                keys[name].add(value)
            # Inline vs outlined square is a non-semantic choice in training.
            alternatives = set()
            for outline in (False, True):
                try:
                    candidate = compile_source(src, outline)
                    alternatives.add(key(encode(candidate, 'R2')))
                except ValueError:
                    pass
            counts['two_v21_compiler_choices'] += int(len(alternatives) == 2)
            counts['matches_v21_compiler'] += int(features['tape'] in alternatives)
            if not host:
                assert features['tape'] in alternatives, r['id']
            code = lower(r['actions'])
            parsed = body(src)
            assert contract(vm, r['actions']) == r['spec']
            for xs, state in ANCHORS:
                assert run(parsed, xs, state) == vm(code, xs, state)[:4]
                counts['auxiliary_anchor_checks'] += 1
            cases = r['public'] + r['hidden'] if host else CASES
            for case in cases:
                xs, state = case[:2]
                expected = run(parsed, xs, state)
                assert expected == vm(code, xs, state)[:4] and expected[3] == xs
                if host:
                    assert expected == truth(case)
                counts['source_vm_checks'] += 1
                counts['overflow_checks'] += int(expected[0] == 6)
    return dict(n=len(rows), source_chars=summary(lengths), source_lines=summary(lines),
                target_rows_without_stop=summary(sizes), counts=counts, opcodes=ops, families=families,
                distinct={k: len(v) for k, v in keys.items()},
                identical_sources_multiple_targets=sum(len(s) > 1 for s in sources.values())), keys


def first_failure(vm, actions, cases):
    try:
        code = lower(actions)
    except ValueError as exc:
        return dict(status='invalid', reason=str(exc))
    for j, case in enumerate(cases):
        got = vm(code, *case[:2])[:4]
        if got != truth(case):
            return dict(status='wrong', index=j, input=case[:2], expected=truth(case), observed=got)
    return dict(status='correct')


def replay(vm, host, translations):
    prior = read(RESULTS / 'transfer.json')['tasks']
    results, examples = {}, []
    counts, first, prefix = Counter(), Counter(), Counter()
    for row in host:
        name = row['id']
        proposal = translations[name]['translation']
        cases = row['public'] + row['hidden']
        want = encode(row['actions'], 'R2')
        got = proposal['tape']
        for a, b in zip(want, got):
            counts['aligned_rows'] += 1
            if a[0] == b[0]:
                counts['aligned_op_matches'] += 1
                for port, role in enumerate(_ROLES[a[0]], 1):
                    if active(a[0], port, 'R2'):
                        group = 'pointer' if role in _SLOTS else 'nonpointer'
                        counts[group + '_given_matching_op'] += 1
                        counts[group + '_matches'] += int(a[port] == b[port])
        ok, reason, _, _ = _one(vm, proposal, cases)
        assert ok == prior[name]['translation']
        trace = (first_failure(vm, proposal['actions'], cases) if proposal['stopped']
                 else dict(status='incomplete', reason=proposal.get('error', 'no STOP')))
        status = trace['status']
        assert ok == (status == 'correct')
        counts[status] += 1
        counts['same_length'] += int(len(want) == len(got))
        if status in ('correct', 'wrong'):
            assert decode(got, 'R2') == proposal['actions']
            counts['legal'] += 1
            if status == 'wrong' and len(examples) < 3:
                examples.append(dict(id=name, source=row['source'], reference=want, predicted=got, **trace))
        mismatch = next((i+1 for i, (x, y) in enumerate(zip(want, got)) if x != y), None)
        if mismatch is None and (len(got) != len(want) or not proposal['stopped']):
            mismatch = min(len(want), len(got)) + 1
        first[mismatch or 0] += 1
        # First boundary where a predicted prefix plus aligned reference suffix fails.
        hybrid = None
        for n in range(mismatch or len(got)+1, len(got)+1):
            try:
                trial = decode(got[:n] + want[n:], 'R2')
            except ValueError:
                failure = 'invalid'
            else:
                failure = first_failure(vm, trial, cases)['status']
            if failure != 'correct':
                hybrid = dict(rows=n, status=failure)
                prefix[failure] += 1
                break
        if hybrid is None:
            prefix['no_failing_splice'] += 1
        results[name] = dict(status=status, reason=reason, first_different_row=mismatch,
                             target_length=len(want), generated_length=len(got), first_failed_splice=hybrid)
    return dict(counts=counts, first_different_row=first, first_failed_splice=prefix,
                tasks=results, examples=examples)


def main(root, output):
    if not __debug__:
        raise RuntimeError('Assertions required')
    torch.set_num_threads(1)
    train, host, translations, fit = load(root)
    with tempfile.TemporaryDirectory() as work:
        vm = engines(Path(work))[0]
        a, t = profile(vm, train)
        b, h = profile(vm, host, host=True)
        common = {k: len(h[k] & t[k]) for k in h}
        matches = replay(vm, host, translations)
    save(output, dict(training=fit, fit_profile=a, evaluation_profile=b,
                      shared_distinct=common, translation=matches))
    print('v22 translation replay', dict(matches['counts']), flush=True)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
