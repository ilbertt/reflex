# Optional Mac scoring pilot

The default live model is the RunPod 14B. This opt-in research service uses a **different, smaller model**. It cannot start through a failed cloud connection. It does not provision infrastructure. Never use private requests or personal disks for this comparison.

## Feasibility

The [Apache 2.0 MLX conversion](https://huggingface.co/mlx-community/Qwen2.5-Coder-7B-Instruct-4bit/tree/019cc73c45c770444708a6dd8690c66243cc5c80) has a 4,284,346,255-byte weight file. Its [configuration](https://huggingface.co/mlx-community/Qwen2.5-Coder-7B-Instruct-4bit/blob/019cc73c45c770444708a6dd8690c66243cc5c80/config.json) specifies 4-bit groups of 64. At 4,096 tokens, 28 layers, four KV heads, 128 channels and two bytes per cache element, the K and V arrays together would add 224 MiB. Execution also needs transient arrays, Python, the browser, QEMU and headroom for macOS.

The Mac inspection on 16 December found Apple M3 Pro, 18 GiB RAM, arm64, macOS 27.2.1, 226 GiB free disk, VM pressure level 2, 3,232 MiB swap occupied and 277,475 free, inactive and speculative 16 KiB pages combined (about 4.23 GiB). Those pages are an optimistic proxy for reclaimable memory. The initial check fails the pilot gate. No inference speed, fidelity, contention or success rate can be inferred from this observation.

## Recheck before any install

Run in a private tmux shell at the repository root. The check uses the standard library. Exit 2 means defer the pilot. Require normal pressure (1), at least 7 GiB of potential headroom and 10 GiB of disk. These conservative pilot thresholds provide margin but cannot guarantee a swap-free run. Do not close applications or change system memory settings automatically.

```bash
p=experiments.native_modality_v25
python3 -m "$p.local" check
```

Only after a passing check and explicit opt-in, create an isolated environment and fetch the model once. The service uses the verified local snapshot, disables remote code and requires a distinct private key. The check runs again at fetch and serve. The service sets [MLX allocator limits](https://ml-explore.github.io/mlx/build/html/python/metal.html) of 6 GiB and 256 MiB cache, and rejects new decisions under elevated pressure. Terminate it immediately if pressure rises.

```bash
set -e
umask 077
p=experiments.native_modality_v25
python3 -m "$p.local" check
venv="$HOME/.reflex-live/mlx25"
uv venv --python 3.12 "$venv"
uv pip install --python "$venv/bin/python" mlx-lm==0.32.2 mlx==0.32.5
"$venv/bin/python" -m "$p.local" fetch
work=$(mktemp -d)
export REFLEX_LIVE_KEY=$(openssl rand -hex 32)
"$venv/bin/python" -m "$p.local" serve --port 8251 >"$work/scorer.log" 2>&1 &
scorer=$!
trap 'kill "$scorer" 2>/dev/null || true' EXIT
tail -n 10 "$work/scorer.log"
```

Repeat the tail command until the ready event appears. Keep commands in the same private shell. No token, key, audio, disk or request text goes in the service log. The [Qwen2 implementation](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/models/qwen2.py) exposes the final hidden state and output projection. Prefill in 128-token chunks, trim the [cache](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/models/cache.py) to the shared prefix, project only the final position, and gather the distinct single-token A–Z scores. The ordinary v24 protocol checks their finite values and argmax. No generated text reaches the machine.

## Paired measurements

Use **only** the first three public v25 numerical sessions from the same commit. For each corresponding synthetic `record.json`, rescore its frozen prompts on the Mac. This reconstructs the original conditioning from the archived initial state, history, questions and previous 14B decisions. Agreement at each step is conditional on the reference prefix. The guest never receives those decisions from this diagnostic.

```bash
python3 -m "$p.local" rescore --record "$record" --port 8251
```

Measure actual objective success independently on Boat. Use a private, authenticated Boat reverse forward from the local service at 8251 to Boat loopback 8251, transfer the ephemeral key through a private file, and set REFLEX_LIVE_KEY in that sandbox only. Use a new output directory. With the verified guest ELF and repository on Boat, run

```bash
python3 -m experiments.native_modality_v25.evaluate "$elf" "$out" --arm numerical --limit 3 --port 8251
```

Compare first proposal, completion, wrong installations, first model latency and complete draft latency against those same three 14B records. Repeat the fixed-prefix measurements with and without a concurrent Mac interactive QEMU demonstration, using a fresh service for each condition. Keep the synthetic disk and playback identical. Report median and nearest-rank p95, MLX peak bytes, process peak RSS and CPU seconds from the scorer log. These counters overlap in unified memory and must not be added. Record any declined starts. Three sessions are a feasibility pilot.

Close the Boat forward, discard the temporary key on Boat, and in the original Mac shell run

```bash
kill "$scorer"
wait "$scorer" || true
trap - EXIT
unset REFLEX_LIVE_KEY
```
