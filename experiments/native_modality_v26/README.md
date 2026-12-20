# Reflex 26 · The Neural Control Unit

**What decides the next meaningful state change?** A scorer can choose an
operation, its arguments and its target again after each observation. The
guest can reject it, stage it, or execute it exactly. A saved calculation
continues after the model goes away. Those are separable claims.

* [Start the Mac client](QUICKSTART.md) · `./reflex-live --v26 --fresh`.
  This defaults to offline. No implicit GPU lease. Use the documented
  authenticated provider or the visibly scripted walkthrough.
* [Results and limitations](REPORT.md) · [Preregistration](RESEARCH_PLAN.md)
  · [independent synthetic panel](panel/README.md) · [authority audit](AUTHORITY.md).
* [Architecture](ARCHITECTURE.md) · [execution cycle](NEURAL_CONTROL_UNIT.md)
  · [actuator matrix](ACTUATORS.md) · [storage evidence](STORAGE_RELIABILITY.md)
  · [acquisition protocol](BEHAVIOR_MATERIALIZATION.md).
* [GS1](GS1_ANALYSIS.md) · [Doppio](DOPPIO_ANALYSIS.md) · [decisions](DECISIONS.md)
  · [delegation](DELEGATION.md) · [continuation log](PROGRESS.md).

## Reproduce on Boat

Use the Linux dependencies and ROM links in the v25 `boat.sh`, including
the v19 CPU environment (`TORCH_PYTHON`) and `QEMU_ROM`. Use a new public
clone, no Git credentials and a fresh absolute scratch path. Avoid a shallow
partial checkout of the experiment itself. Have at least 40 GB scratch
available. Use a time-limited included sandbox only.

```bash
export GIT_MASTER=1
bash experiments/native_modality_v26/reproduce.sh /tmp/check26
```

Default mode rebuilds both media from digest-pinned public inputs, checks
the generated manifest, runs the legacy suite and repeats the non-neural
experiments. It regenerates **no** pretrained model outputs. Optional
`FILM_PYTHON` points to a Python with Playwright 1.51.0 and its FFmpeg
installed, with Chrome at `/usr/bin/google-chrome`. The recorder uses
scripted choices, an emulated guest and a real service disconnect. It
starts at a running blank machine and cold-boots the same disk.

`REFLEX_V26_RESTORE_ONLY=1` skips the predecessor rebuild and legacy suite.
Set `REFLEX_V26_CACHE` to the directory containing the boot delta before
publication. The boot identities are in `results/images.json`. `results/SHA256SUMS`
records archived artifacts; a recorded digest alone is not public availability.

After publication, on a fresh public checkout, verify **all** listed assets
and re-execute the recorded numerical graphs, literal operations and guided
film receipts without model weights. Use two new directories:

```bash
bash experiments/native_modality_v26/verify_evidence.sh /tmp/assets26 /tmp/check-assets26
```

`REFLEX_ARCHIVED_ONLY=1` accepts a directory populated with the CPU,
GPU pilot and reactive manifests' files instead of downloading them again.
`gpu-pilot.log` records verification of the two numerical traces and
three retained logs, plus regrading the eight GS1 and twelve Qwen cells.
`reactive.log` records a replay of the four A40 event arms from the
archived score vectors. Neither command reruns inference. Image
reconstruction also needs the public v11 base. The attached Boat receipts
identify the earlier source revisions they verify. They are **not** a
clean-clone receipt for the latest host code. See [the verification
scope](REPORT.md#reproduction-scope).

## Evaluation

Run from the root. Give each arm a new directory. No raw disks in Git.

```bash
p=experiments.native_modality_v26
elf=.runs/v26/reflex-v26.elf
python3 -m "$p.panel.check"
python3 -m "$p.evaluate" B /tmp/b0 --arm disabled
python3 -m "$p.evaluate" B /tmp/b0 --score
python3 -m "$p.resources" /tmp/fifo --image "$elf" --arm fifo
python3 -m "$p.guest.materialize_check" "$elf" /tmp/d-check
# Release assets: use an empty directory for anonymous verification.
python3 -m "$p.evidence" /tmp/evidence
# Separate GPU pilot: fetch the five listed files and regrade the traces.
python3 -m "$p.evidence" /tmp/evidence --gpu-pilot
# Reactive experiment: fetch and reconstruct per-event decisions and compare grades.
python3 -m "$p.evidence" /tmp/evidence --reactive
# Archived comparisons only, from the directory of verified evidence assets:
python3 -m "$p.scorecard" /tmp/evidence
python3 -m "$p.paired" /tmp/evidence
python3 -m "$p.bench_report" /tmp/evidence/boat-benchmark.jsonl
python3 -m "$p.trace_replay" /tmp/evidence/boat-D.tgz "$elf" /tmp/literal-replay
python3 -m "$p.reuse" "$elf" /tmp/evidence /tmp/reuse-offline
python3 -m "$p.guest.guided_replay" "$elf" /tmp/evidence /tmp/guided-replay
# Optional, with the film environment on Boat:
"$FILM_PYTHON" -m "$p.client.readback" "$elf" /tmp/guided-replay/guided.raw /tmp/cold-views
```

For fresh inference provide an authorized service as in the quick start.
```bash
python3 -m "$p.evaluate" A /tmp/qwen-a --arm qwen --port 8263 --image "$elf"
python3 -m "$p.evaluate" B /tmp/gs-b --arm gs1 --port 8261
python3 -m "$p.materialize" /tmp/qwen-d --image "$elf" --port 8263
```

B variants are `order`, `handles`,
`mask`, `shuffle`. For `hybrid`, `--second` is a Qwen **score** port;
for `objective`, it is a separate **discussion** port. `resources` uses
`--reason-port` for the optional second scorer. `materialize` runs separate
autonomous and requested trials. Apply
the protocol before scoring; do not combine exploration and primary arms.

Supplemental experiments on prepared Boat hosts, not the preregistered
comparison (see [decision log](DECISIONS.md)). For the last command make
the film dependencies available to the 3.11 interpreter. The recorder
scripts only the operator, including consent to unsuccessful proposals.

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
bash experiments/native_modality_v26/boat_cpu.sh /tmp/supplement editor
bash experiments/native_modality_v26/boat_cpu.sh /tmp/supplement linked
# Start with the verified boat-linked.tgz in /tmp/evidence:
bash experiments/native_modality_v26/boat_cpu.sh /tmp/evidence reuse
timeout -k 15 4200 /tmp/native/bin/python -m "$p.benchmark" /tmp/boat-benchmark.jsonl --boat-cpu /tmp/gs
timeout -k 15 900 /tmp/native/bin/python -m "$p.client.native_record" /tmp/reflex-v26.elf /tmp/gs /tmp/guided
```
