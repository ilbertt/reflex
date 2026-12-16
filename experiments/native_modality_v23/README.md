# V23 · Preserving programming intelligence

This is an experimental candidate. A preregistered target is not a measured result. The latest verified public milestone remains [v22](../native_modality_v22/REPORT.md).

[Research plan](RESEARCH_PLAN.md) · [Architecture](ARCHITECTURE.md) · [Representations](REPRESENTATIONS.md) · [Prior audit](V22_AUDIT.md) · [Guest](guest/README.md)

## Boat preparation

Follow [AGENTS.md](../../AGENTS.md). Use a new sandbox and a fresh absolute output directory. Set TORCH_PYTHON to the Boat CPU environment with torch 2.6.0, transformers 4.51.3, accelerate 1.6.0, safetensors and matplotlib. Use the existing v19 build dependencies, including the x86-64 QEMU firmware and compiler. In tmux from the root of the combined checkout run

```bash
set -euo pipefail
p=experiments.native_modality_v23
v=experiments/native_modality_v23
d=/home/user/v23
mkdir "$d"
bash "$v/historical.sh" "$d/prior"
bash "$v/pilot.sh" "$d/data"
mkdir "$d/capacity"
"$TORCH_PYTHON" -m "$p.tiny" "$d/data/lab/fit" "$d/capacity"
```

Record digests of the development and sealed partitions before fitting. Inspect the v22 audit, aliases, coverage and bounded pilot measurements. Run the independent guest stages with the verified v19 base and v20 through v22 exports. Keep the final prompt and witness files off the GPU until their respective stages.

## RunPod and Boat handoffs

Use a pinned clean training checkout without fresh.json, the guest panel or any hidden cases. Use the [prior GPU environment](../native_modality_v22/TRAIN.md). Set FIT to the training projection at data/lab/fit, PLANS to data/plans and GEN to a new output directory. In tmux use

```bash
p=experiments.native_modality_v23
python -m "$p.train" "$FIT" "$GEN" "$PLANS/pilot.json"
```

Return each wave to Boat. Use `python3 -m "$p.score" pilot "$LAB" "$GEN" "$OUT/pilot.json"` on Boat with LAB set to data/lab. Read the model choice. Repeat training with the selected small-recall.json or medium-recall.json and score with stage recall. Budget the fixed comparison against measured runtime before running the corresponding fits.json. Stage select on Boat fixes the architecture before any final inference. Save all logs, adapter digests and selections.

For inference use `python -m "$p.predict" "$INPUT" "$GEN" "$GEN/$STAGE" "$MODEL" "$ARM" "$STAGE"`. First give direct only public-test.json, public-fresh.json, public-history.json and change.json. Hash the outputs before transferring source-test.json, source-fresh.json and source-history.json for translation. Supply guided.json last for the guided stage. Historical reruns use stage historical, the original v22 translator directory as second argument and fit22.json and privileged.json from the audit. Do not mix the medium historical model with the selected backbone.

Return all outputs to Boat. Run `python3 -m "$p.score" final "$LAB" "$GEN" "$OUT/study" "$ARM"` and profile and plot as in [reproduce.sh](reproduce.sh). Repeat the chosen seed from a separate checkout if affordable. Keep expensive data, guest images and weights outside Git. Replay with a fresh public checkout and digest-verified archives before tagging.
