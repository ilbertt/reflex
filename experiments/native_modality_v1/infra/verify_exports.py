"""Verify deployed native bundles against the original exports and the three recorded demos."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from audit_challenge import stress
from corpus import verify
from edit_control import Fixture, PREFIX, dataset_rows, trial
from modeling import load_for_inference, read_inference_adapter
from native_path import link


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def check_one(name, old_file, bundle_file, backbone):
    old, bundled = map(read_inference_adapter, (old_file, bundle_file))
    a, b = old['parameters'], bundled['parameters']
    if old['spec'] != bundled['spec'] or a.keys() != b.keys() or not all(
        a[k].dtype == b[k].dtype and torch.equal(a[k], b[k]) for k in a
    ):
        raise ValueError(f'{name}: trainable tensors or configuration changed')
    if name == 'edit':
        task = next(r for r in dataset_rows() if r['request'] == 'Set A to 7.')
        prompt = PREFIX + task['request']
        expected = read(ROOT / 'results/demo/verification.json')['edit_result']['generated_ids']
    else:
        folder, source = ('demo', 'verified') if name == 'native' else ('human-demo', 'challenge')
        target = read(ROOT / 'results' / folder / 'verification.json')['id']
        task = next(r for r in map(json.loads, (ROOT / f'dataset/{source}.jsonl').read_text().splitlines()) if r['id'] == target)
        observation = read(ROOT / 'results' / folder / 'new/attempt.json')
        prompt, expected = observation['prompt'], observation['generation']['ids']
    options = dict(max_tokens=24 if name == 'edit' else 256, constrained=name != 'edit')
    engine = load_for_inference(backbone, old_file, 'native')
    legacy, = engine.generate([prompt], **options)
    if not all(torch.equal(t.cpu(), bundled['anchors'][k]) for t, k in
               [(engine.native.inputs, 'anchor.inputs'), (engine.native.outputs, 'anchor.outputs')]):
        raise ValueError(f'{name}: bundled anchors differ from original numerical tables')
    del engine
    gc.collect()
    with patch('modeling.semantic_spelling', side_effect=AssertionError('mnemonic reconstruction')):
        with patch('modeling.AutoTokenizer.from_pretrained', side_effect=AssertionError('tokenizer at load')):
            engine = load_for_inference(backbone, bundle_file, 'native')
        output, = engine.generate([prompt], **options)
    if output['stop_reason'] != 'commit' or expected != output['ids'] or legacy['ids'] != output['ids']:
        raise ValueError(f'{name}: generated command stream differs')
    if name == 'edit':
        with tempfile.TemporaryDirectory() as work:
            passed = trial(Fixture(Path(work)/'fixture.sqlite'), task, expected, 'commit')['functional_pass']
    elif name == 'native':
        passed = verify(task, link(expected))['functional_pass']
    else:
        passed = stress(task, link(expected))['passed']
    if not passed:
        raise ValueError(f'{name}: functional check failed')
    return dict(trainable_tensors=len(a), trainable_tensors_identical=True, anchor_dtype='bfloat16',
                anchor_shape=list(bundled['anchors']['anchor.inputs'].shape), equivalent_anchors=True,
                original_sha256=digest(old_file), bundled_sha256=digest(bundle_file),
                generated_symbols=len(expected), identical_to_original_and_recorded=True, functional_pass=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original', type=Path, required=True)
    parser.add_argument('--bundled', type=Path, required=True)
    parser.add_argument('--backbone', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    checks = {}
    for name in ('native', 'native-views', 'edit'):
        filename = name + '.safetensors'
        checks[name] = check_one(name, args.original/filename, args.bundled/filename, args.backbone)
        print(name, checks[name]['generated_symbols'], 'symbols verified', flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(checks, indent=2)+'\n')
