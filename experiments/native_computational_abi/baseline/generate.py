"""Greedy generation from the pinned release. Saves every raw completion before evaluation."""
import argparse
import json
import platform
import time
from pathlib import Path

MODEL = "alesha-pro/I-Deleted-Linux-ZeroApp-2B"
REV = "e3dd18c9f97bda59264b8b9010fb4e5d3d2e6ede"
SYSTEM = ("You are Zero-App OS codegen. Emit ONLY pure compact x86-64 uasm (no comments, no prose, no <think>) "
          "for the 160x120 1-frame ABI: r15=fb_ptr(0x20400000), r14=640, r13d=input5(1L,2R,4U,8D,16A), "
          "r12d=ticks_ms, Arena=0x10100000(64KiB persistent), end with xor eax,eax; jmp exit.")
PROMPTS = [
    ("arkanoid", "demo", "arkanoid"),
    ("flappy", "demo", "flappy bird"),
    ("snow", "demo", "Falling white/cyan snow on 160x120 accumulating at bottom. Left/Right blows wind, Action triggers blizzard."),
    ("paddle", "paraphrase", "Build a brick breaker with a moving ball, destructible bricks and a paddle that follows left and right."),
    ("lamp", "unfamiliar", "Display a solid blue screen while Action is held down, otherwise a solid red screen."),
    ("meter", "unfamiliar", "Start with a black screen. Each frame Right is held increase a persistent white horizontal bar by one pixel, up to 160. Fill the full height of the screen with the bar."),
]

def extract(raw):
    text = raw.strip()
    if text.startswith('<think>') and '</think>' in text:
        text = text.split('</think>', 1)[1].lstrip()
    if text.startswith(chr(96) * 3):
        text = text.partition('\n')[2]
    return text.split(chr(96) * 3, 1)[0].strip() + '\n'

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--backend', choices=['cuda', 'mlx'], required=True)
    p.add_argument('--checkpoint', help='local pinned release directory')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--max-tokens', type=int, default=2048)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    if not args.checkpoint:
        from huggingface_hub import snapshot_download
        args.checkpoint = snapshot_download(MODEL, revision=REV, allow_patterns=['*.json', '*.safetensors'])
    loaded = time.perf_counter()
    if args.backend == 'mlx':
        import mlx.core as mx
        from mlx_lm import load, stream_generate
        model, tokenizer = load(args.checkpoint)
        mx.eval(model.parameters())
        def generate(prompt):
            started = time.perf_counter()
            ids = []
            for part in stream_generate(model, tokenizer, prompt, max_tokens=args.max_tokens):
                ids.append(part.token)
            elapsed = time.perf_counter() - started
            return ids, elapsed, part.prompt_tokens
        device = mx.device_info()['device_name']
    else:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
        model = AutoModelForCausalLM.from_pretrained(args.checkpoint, dtype=torch.bfloat16).to('cuda').eval()
        device = torch.cuda.get_device_name()
        def generate(prompt):
            encoded = tokenizer(prompt, return_tensors='pt').to('cuda')
            n = encoded.input_ids.shape[1]
            torch.cuda.synchronize()
            started = time.perf_counter()
            with torch.inference_mode():
                out = model.generate(**encoded, max_new_tokens=args.max_tokens, do_sample=False,
                                     pad_token_id=tokenizer.eos_token_id)
            torch.cuda.synchronize()
            return out[0,n:].tolist(), time.perf_counter()-started, n
    ready = time.perf_counter()
    for name, category, request in PROMPTS:
        path = args.out / (name + '.json')
        if path.exists():
            raise FileExistsError(f'Use a fresh output directory to preserve attempts: {path}')
        prompt = SYSTEM + '\n\nTask: ' + request + '\n\n' + chr(96)*3 + 'uasm\n'
        row = dict(id=name, category=category, request=request, prompt=prompt, model=MODEL, revision=REV,
                   backend=args.backend, device=device, host=platform.machine(), max_tokens=args.max_tokens,
                   decoding='greedy', checkpoint_resolution_s=loaded-start, model_load_s=ready-loaded)
        try:
            ids, elapsed, n = generate(prompt)
            t = time.perf_counter()
            raw = tokenizer.decode(ids, skip_special_tokens=True)
            row.update(output_ids=ids, raw=raw, source=extract(raw), completion_tokens=len(ids),
                       prompt_tokens=n, generate_s=elapsed, text_decode_s=time.perf_counter()-t)
        except Exception as exc:
            row.update(error=repr(exc))
        path.write_text(json.dumps(row, indent=2)+'\n')
        print(name, row.get('completion_tokens'), row.get('generate_s'), row.get('error', ''), flush=True)

if __name__ == '__main__':
    main()
