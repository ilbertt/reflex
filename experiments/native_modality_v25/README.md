# Reflex Personal

A natural request can change a running numerical computation. Point to a field or function, submit a goal and inspect what the model proposes. Save it once and use it while disconnected. This prototype runs in an emulated x86-64 guest. It supports signed numbers, short text, dates, a table of 256 rows and four independently addressable scalar computations.

[Quick start](QUICKSTART.md) · [Watch the live session](https://github.com/ilbertt/reflex/releases/download/native-modality-v25-evidence/reflex-personal.mp4) · [Try the replay](https://github.com/ilbertt/reflex/releases/download/native-modality-v25-evidence/replay.mp4) · [Private trial](PERSONAL_TRIAL.md)

![The computation installed on a new row event](results/installed.png)

## Review the system

[Architecture](ARCHITECTURE.md) · [Functions and scoped edits](FUNCTION_REFERENCES.md) · [Storage reliability](STORAGE_RELIABILITY.md) · [Local inference pilot](LOCAL.md) · [Frozen protocol](RESEARCH_PLAN.md) · [Panel](panel/README.md) · [Report](REPORT.md) · [Metrics](results/metrics.json) · [Decisions](DECISIONS.md) · [Delegation](DELEGATION.md) · [Progress](PROGRESS.md)

## Repeat the verified experiment

Use a fresh authorized Boat machine with uv, sudo and at least 60 GB free. No GPU, account credentials or private disks are needed for numerical replay. Run inside tmux. The predecessor bootstrap downloads large public evidence and builds legacy media.

```bash
git clone --branch native-modality-v25-evidence https://github.com/ilbertt/reflex.git
cd reflex
git config core.hooksPath .githooks
bash experiments/native_modality_v25/reproduce.sh /home/user/personal-replay
```

This checks downloads against the committed SHA256SUMS, restores the media delta on the pinned v11 base, rebuilds ELF and UEFI, tests controller and guest contracts, runs the legacy suites and checks replay on disposable disks. Recorded alternatives must match before the replay can use archived numerical choices. The v24 historical workload replays the admitted mutation stream and probes separately. A verified predecessor directory can be passed as REFLEX_V25_PREREQ with TORCH_PYTHON and QEMU_ROM set. REFLEX_V25_CACHE may point to a local mirror. Digests are checked either way.

For new scores start the authorized 14B service separately using [gpu.py](gpu.py) and the [pinned provider](../native_modality_v24/service.py). The development setup used the signed-in MCP for resource management and a private reverse forward to the Boat evaluator. Match the private session key through REFLEX_LIVE_KEY and connect the port over loopback. Never copy personal disks or transcripts into the research environment. From Boat in the checkout, with ELF pointing at the built guest and PORT at the private forward, use new destinations.

```bash
p=experiments.native_modality_v25
for arm in numerical blind unscoped v24 shuffle disabled; do
  python3 -m "$p.evaluate" "$ELF" "/home/user/$arm" --arm "$arm" --port "$PORT"
done
python3 -m "$p.historical" "$ELF" /home/user/historical --port "$PORT"
```

Restart the model process and use a separate checkout with the same model revision to repeat the numerical arm. The [release](https://github.com/ilbertt/reflex/releases/tag/native-modality-v25-evidence) contains live25.tgz with synthetic decisions, timing and rejected previews, recovery25.tgz with regression traces, workspaces25.tgz with synthetic raw disks, the boot bundle, replay data and videos. Download [the independent receipt](https://github.com/ilbertt/reflex/releases/download/native-modality-v25-evidence/clean-checkout-verification.json) separately. No personal data is needed or included.
