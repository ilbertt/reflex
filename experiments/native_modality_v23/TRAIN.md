# V23 training and replay boundaries

The CPU replay rebuilds the corpus, the fully trained tiny transformer and the guest. The hosted coding models have separate steps. Training and host inference require a separately authorized secure RunPod. Use Boat for data and decisions and a single GPU for neural trials. Never copy a hidden example or an answer key to the free prediction job. The panels are public after release and cannot be made blind retrospectively.

## Environment

The host fits used a secure A40, 55 GB temporary disk, Python 3.11 and the RunPod PyTorch 2.4.0 CUDA 12.4.1 devel image, with transformers 4.51.3, accelerate 1.6.0, huggingface-hub 0.36.2 and safetensors. Adapter metadata records the actual installed torch version. Both coding models use the pinned revisions in [v22/gpu.py](../native_modality_v22/gpu.py). Code uses bf16, SDPA and frozen pretrained weights with optional low-rank updates. Use no GPU service credentials in the clone. Set HF_HUB_DISABLE_XET=1, HF_HUB_DISABLE_TELEMETRY=1, TOKENIZERS_PARALLELISM=false, OMP_NUM_THREADS=2, OPENBLAS_NUM_THREADS=1. Use offline mode once checkpoints are present. Do not mix the medium historical model with the selected small backbone.

The original training checkout is b7b315da3e760c68ce725f2aa9bd6e5d5f6fbd6c. It excludes the fresh panel. The separate same-device refit checkout is 818b4a9bd1dbfd889d598edbd12d25a010b1be5c. Model sources were compared before the repeat. The supplemental teacher readout uses fields_gpu.py from 4c21afb. The model never reads Git history, the judge, case data or target programs in direct inference.

## Staging on Boat

With the CPU environment specified in README.md, run the following in tmux from a clean full checkout. Use a new absolute scratch directory. The smaller pilot must pass before the complete 1,040 records are generated.

```bash
set -euo pipefail
p=experiments.native_modality_v23
v=experiments/native_modality_v23
d=/home/user/v23
mkdir "$d"
bash "$v/historical.sh" "$d/prior"
bash "$v/pilot.sh" "$d/data"
cmp "$v/results/manifest.sha" "$d/data/manifest.sha"
python3 -m "$p.micro" prepare "$d/prior" "$d/micro"
mkdir "$d/capacity"
"$TORCH_PYTHON" -m "$p.tiny" "$d/data/lab/fit" "$d/capacity"
```

Pilot data are a smoke test. All reported laboratory scores use the full generated files. For the historical correction use the original translator from prior/gen/full/translate and the fit22.json and privileged.json produced by historical.sh. Run the historical stage separately from free prediction. Measure source token lengths, round trips, corrected teacher scores and identity of regenerated v22 translations with historical_check.py.

## GPU stages and selection on Boat

Set p as above in both shells. On RunPod let I be an empty input directory and O the output directory. Transfer only data/lab/fit and data/plans as I/lab/fit and I/plans for training. First run

```bash
python -m "$p.train" "$I/lab/fit" "$O" "$I/plans/pilot.json"
```

Return that output tree to Boat as GEN. Evaluate there with `python3 -m "$p.score" pilot "$d/data/lab" "$GEN" "$d/pilot.json"`. Repeat with small-recall.json and stage recall. Budget the fixed comparison against measured runtime before running small-fits.json and scoring stage select. The selected arm was D. Verify all 21 adapters with breakdown.hashes and lock the decision as in [selection.sha](results/selection.sha). Preserve all seeds and do not select again from final scores. Run the auxiliary old-pair control using I/micro and I/micro/plan.json with the same train entry point but separate output subdirectories as specified by the plan. Use micro.py score on Boat.

For inference run `python -m "$p.predict" "$I/$stage" "$O" "$O/$stage" small D "$stage"` with the following transfers in order. Return each batch with a sorted SHA-256 manifest of its JSON files, relative to O, before sending the next input.

1. For direct use public-test.json, public-fresh.json, public-history.json and change.json only. T7 consumes just the prompt. Keys associate proposals with goals.
2. For translation use source-test.json, source-fresh.json and source-history.json. These are conventional implementations, never reference tapes.
3. For guided use guided.json. This includes privileged teacher inputs. Keep all diagnostics outside the free evaluation.

For offline.py also copy source-test.json to I/direct after all earlier stages. Run `python -m "$p.offline" "$I/direct" "$O" "$O/offline" small D`. This checks mapped conventional decoding, translates every unedited conventional attempt and holds final weights fixed while reverting action rows to initial anchors. Run `python -m "$p.fields_gpu" "$I" "$O" "$O/fields"` for extra teacher diagnostics. The archived results use separate folders.

## Independent GPU check

Start a clean second checkout on the same GPU. Run the one-cell plan consisting of the D-23 entry from small-fits.json, with output under O/repeat. Reload the original and the new adapters separately through train.load. For each, use train.predict on the 115 source-test inputs in T3 mode and the 24 public-fresh inputs in T7 mode. Save each map as T3-reload.json, T3-refit.json, T7-reload.json and T7-refit.json under O/repeat. The repeat helper in receipt.py checks both model digests and complete numerical records. This shares a GPU and model cache. It does not test different hardware.

The CPU evaluator grade in score.py admits no missing stop, malformed action stream, invalid graph or case mismatch. It independently runs the stack semantics and lowered R16 for new valid numerical drafts. Conventional code uses a bounded interpreter. A graph may differ from the witness and pass. See reproduce.sh for all rescoring, guest, crash and decision checks.

The post-lock literal probe uses factor.py prepare with the lab directory and an output JSON path on Boat. Copy only that JSON to the GPU. Run factor.py infer with that file, the GPU output root and a new subdirectory named factor. The CPU score command in reproduce.sh verifies every alternative. The two supplemental scripts were staged from the v23 implementation after the controlled predictions were sealed. No training or checkpoint selection used the results.
