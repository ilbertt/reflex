"""Opt-in Apple Silicon scoring pilot. No implicit downloads or service fallback."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import resource
import shutil
import statistics
import subprocess
import threading
import time

from ..native_modality_v24.service import Remote, Server, token

NAME = 'mlx-community/Qwen2.5-Coder-7B-Instruct-4bit'
REV = '019cc73c45c770444708a6dd8690c66243cc5c80'
WEIGHTS = '56a3d94706833f753e6c6b47ea57af8ef638cd8cc1d74eca1142ba640b26060e'
GIB = 1 << 30


def system(*args):
    return subprocess.check_output(args, text=True, timeout=5).strip()


def pressure():
    return int(system('/usr/sbin/sysctl', '-n', 'kern.memorystatus_vm_pressure_level'))


def inspect():
    if platform.system() != 'Darwin' or platform.machine() != 'arm64':
        return dict(ready=False, reason='Native Apple Silicon Python required')
    stat = system('/usr/bin/vm_stat')
    size = int(re.search(r'page size of (\d+)', stat)[1])
    pages = sum(int(re.search(rf'Pages {kind}:\s+(\d+)', stat)[1])
                for kind in ('free', 'inactive', 'speculative'))
    headroom = pages * size
    disk = shutil.disk_usage(Path.home()).free
    level = pressure()
    return dict(model=NAME, revision=REV, os=platform.mac_ver()[0], arch=platform.machine(),
                memory=int(system('/usr/sbin/sysctl', '-n', 'hw.memsize')),
                pressure=level, possible_free_bytes=headroom, disk_free_bytes=disk,
                ready=level == 1 and headroom >= 7 * GIB and disk >= 10 * GIB)


def snapshot(download):
    from huggingface_hub import snapshot_download
    folder = Path(snapshot_download(NAME, revision=REV, token=False,
                                     local_files_only=not download,
                                     allow_patterns=['*.json', '*.txt', 'model.safetensors']))
    with (folder / 'model.safetensors').open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != WEIGHTS:
            raise ValueError('Weight digest mismatch')
    return folder


class Scorer:
    """One serialized Qwen2 cache. Return the same A–Z projection as v24."""
    def __init__(self):
        import mlx.core as mx
        from mlx_lm import load
        if not mx.metal.is_available():
            raise RuntimeError('Metal unavailable')
        mx.set_memory_limit(6 * GIB)
        mx.set_cache_limit(GIB // 4)
        self.model, self.tok = load(str(snapshot(False)), trust_remote_code=False,
                                    tokenizer_config={'trust_remote_code': False})
        self.letters = []
        for i in range(26):
            word, = self.tok.encode(chr(65+i), add_special_tokens=False)
            self.letters.append(int(word))
        if len(set(self.letters)) != 26:
            raise ValueError('Distinct single-token candidates required')
        self.prefix = []
        self.lock = threading.Lock()
        self.checked = 0

    def choose(self, messages, choices, cancelled):
        import mlx.core as mx
        from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache
        start = time.perf_counter()
        if not messages or messages[-1]['role'] != 'user' or not 1 <= len(choices) <= 26:
            raise ValueError('Invalid conditioning')
        labels = [chr(65+i) for i in range(len(choices))]
        legend = '\n'.join(f'{key}. {choice}' for key, choice in zip(labels, choices))
        suffix = (f"\n\nCandidate legend:\n{legend}"
                  f"\nReply with exactly one uppercase letter ({', '.join(labels)}) and nothing else.")
        chat = [*messages[:-1], dict(role='user', content=messages[-1]['content'] + suffix)]
        with self.lock:
            if time.monotonic() - self.checked > 1:
                if pressure() != 1:
                    raise RuntimeError('Memory pressure elevated. Stop the local pilot.')
                self.checked = time.monotonic()
            ids = list(self.tok.apply_chat_template(chat, tokenize=True, add_generation_prompt=True))
            if not 1 <= len(ids) <= 4096:
                raise ValueError('Token budget exceeded')
            reuse = 0
            for old, new in zip(self.prefix, ids[:-1]):
                if old != new:
                    break
                reuse += 1
            drop = len(self.prefix) - reuse
            self.prefix = []  # never reuse an interrupted forward
            if not reuse or (drop and trim_prompt_cache(self.cache, drop) != drop):
                self.cache = make_prompt_cache(self.model)
                reuse = 0
            for i in range(reuse, len(ids), 128):
                if cancelled.is_set():
                    raise InterruptedError()
                hidden = self.model.model(mx.array([ids[i:i+128]]), cache=self.cache)
                mx.eval(hidden, [c.state for c in self.cache])
            letters = self.letters[:len(choices)]
            logits = self.model.lm_head(hidden[:, -1:, :])[0, 0]
            vals = logits[mx.array(letters)].astype(mx.float32).tolist()
            if not all(map(math.isfinite, vals)) or cancelled.is_set():
                raise RuntimeError('Invalid or cancelled result')
            self.prefix = ids
            elapsed = (time.perf_counter()-start)*1000
            print(json.dumps(dict(ms=elapsed, gpu_peak=mx.get_peak_memory(),
                                  rss_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                                  cpu_seconds=time.process_time())), flush=True)
            return dict(index=vals.index(max(vals)), scores=vals, ids=letters, ms=elapsed,
                        prefill=len(ids)-reuse, reused=reuse)


def stats(values):
    return dict(n=len(values), median=statistics.median(values),
                p95=sorted(values)[math.ceil(.95*len(values))-1]) if values else dict(n=0)


def rescore(path, port):
    """Condition on archived 14B prefixes, never insert a reference in the guest."""
    from .controller import SYSTEM, context
    remote = Remote(port)
    rows = []
    try:
        for i, attempt in enumerate(json.loads(path.read_text())['attempts']):
            request = attempt['request']
            history = [dict(role=m['role'], text=m['text']) for m in attempt['history'][-4:]]
            msg = (f"Recent: {history}\n{context(attempt['before'])}\n"
                   f"Point: {attempt['point']}\nRequest: {request}")
            messages = [dict(role='system', content=SYSTEM), dict(role='user', content=msg)]
            for j, choice in enumerate(attempt['decisions']):
                question, options = choice['question'], choice['options']
                query = messages + [dict(role='assistant', content='Ready for the next decision.'),
                                    dict(role='user', content=f'User request: {request}\n{question}')]
                result = remote.choose(query, options, threading.Event())
                if result['ids'] != choice['ids']:
                    raise ValueError('Candidate IDs changed')
                rows.append(dict(attempt=i, step=j, reference=choice['index'], local=result['index'],
                                 reference_ms=choice['ms'], local_ms=result['ms']))
                messages.extend([dict(role='assistant', content='I will choose one option.'),
                                 dict(role='user', content=question.split(' Changes so far:')[0][:140]),
                                 dict(role='assistant', content=options[choice['index']]),
                                 dict(role='user', content='Continue the same request.')])
                if len(messages) > 50:
                    messages = messages[:2] + messages[-48:]
    finally:
        remote.cancel()
    print(json.dumps(dict(n=len(rows), matched=sum(x['reference'] == x['local'] for x in rows),
                          local_ms=stats([x['local_ms'] for x in rows]),
                          first_ms=stats([x['local_ms'] for x in rows if x['step'] == 0]),
                          rows=rows)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['check', 'fetch', 'serve', 'rescore'])
    parser.add_argument('--port', type=int, default=8251)
    parser.add_argument('--record', type=Path)
    args = parser.parse_args()
    if args.action == 'rescore':
        if not args.record:
            parser.error('Supply --record with a synthetic numerical record.json')
        return rescore(args.record, args.port)
    health = inspect()
    print(json.dumps(health), flush=True)
    if args.action == 'check':
        raise SystemExit(0 if health['ready'] else 2)
    if not health['ready']:
        raise SystemExit('Local pilot declined. Require normal pressure, 7 GiB headroom and 10 GiB disk.')
    if args.action == 'fetch':
        snapshot(True)
        print('Pinned 4-bit MLX snapshot verified')
        return
    token()
    os.environ['HF_HUB_OFFLINE'] = '1'
    scorer = Scorer()
    smoke = scorer.choose([dict(role='user', content='Select a data type for counting items.')],
                          ['Integer', 'Text', 'Date'], threading.Event())
    with Server(scorer, args.port) as server:
        print(json.dumps(dict(ready=True, model=NAME, port=args.port, smoke=smoke)), flush=True)
        server.serve_forever()


if __name__ == '__main__':
    main()
