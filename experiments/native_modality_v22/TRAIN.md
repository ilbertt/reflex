# Reproducing numerical training

The CPU replay and GPU workflows are separate. The CPU workflow regenerates the data and re-executes saved model outputs. Never substitute a replay for a new fit. Training requires a separately authorized RunPod. The study used one secure A40, Python 3.11, PyTorch 2.4.1 with CUDA 12.4, transformers 4.51.3, accelerate 1.6.0, huggingface-hub 0.36.2 and safetensors. [gpu.py](gpu.py) pins every backbone revision. Use the same device, libraries, seeds, batch order and precision when testing repeatability. Cross-hardware equality is an open question.

## Data boundary

Start in the root of a clean checkout on Boat with Python assertions enabled. Use a fresh path for each output. The [CPU replay](reproduce.sh) gives the checksummed input commands. For new experiments, run [pilot.sh](pilot.sh) with an empty output path. It creates a private sealed tree and a data directory. The publication-stage name for that data directory is balanced. Use [extend.py](extend.py) with the pilot root and balanced as inputs to prepare expanded. Use alternate.py with balanced/train as input to prepare author. Use audit.py to verify separation before training.

On the GPU, use a checkout without hidden answers. The main fit at 1a5edff and independent checkout at 677f5f3 contain no v22 panel generator or witnesses. Read the plan files from the evidence archive as data. Copy only balanced/train, expanded and author into a dedicated GPU input directory as train, expanded and author. The train directory contains training-only action labels, source, derived specifications and unscored development prompts. Neither a final prompt nor a hidden example is needed for training. Do not copy the full archive or the evaluation steward to a training environment.

## Fit stages

Use a shell under tmux and save all logs outside Git. Set I to that input directory, O to an empty output directory and P to a directory of JSON plan files. Set `HF_HUB_DISABLE_XET=1`, `TOKENIZERS_PARALLELISM=false`, `OMP_NUM_THREADS=2` and `OPENBLAS_NUM_THREADS=1`. Run from the repository root.

```bash
p=experiments.native_modality_v22
python -m "$p.batch" "$P/pilot-plan.json" "$I" "$O/pilot"
python -m "$p.batch" "$P/devrep-plan.json" "$I" "$O/devrep"
python -m "$p.batch" "$P/devlarge-plan.json" "$I" "$O/devlarge"
```

On Boat, use selection.py with sealed/dev.json, the pilot or devrep directory, and a new filename. Compare the decisions with [backbone](results/pilot-selection.json) and [representation](results/devrep-selection.json) selection. In a retrospective repeat, leave the original choices fixed. Use [plan.json](results/plan.json) for the full sweep and the supplemental list in [stages.json](results/stages.json) for the extra trials.

```bash
python -m "$p.batch" "$P/sweep-plan.json" "$I" "$O/full"
python -m "$p.batch" "$P/extra-plan.json" "$I" "$O/full"
```

The runner writes one folder per cell, never overwriting an existing folder. It holds only one adapted interface at a time. Frozen weights are shared without carrying learned deltas across cells. Every 128 steps and at the final update it atomically replaces the recovery copy of the adapter and records its hash. If interrupted, preserve the partial directory separately and refit the incomplete cell from its original seed. Recovery copies lack optimizer state. Do not splice two runs together.

Each numerical draw predicts one row at a time, with teacher forcing during training. AdamW uses 0.0015 on the modality head and 0.00025 on low-rank weights, cosine decay toward 0.00005 and global gradient clipping at one. Numerical training combines opcode cross-entropy, twice the active field loss and an auxiliary 0.1 weight on typed output/state relations. The conventional loss samples up to 128 valid next-token positions per minibatch to bound the vocabulary projection. Numerical, conventional and progressive schedules match task draws and optimizer updates. They differ in sequence length, vocabulary cost and the number of numerical targets. Compare elapsed compute separately.

The v21 comparison uses the unchanged 160-channel external head and its original optimizer with batch 24. The instability replay uses the original v21 4k train and 256 development projections rather than v22 targets. Prepare them from the verified v21 bank as in v21 inputs.py, using only training source, labels, actions, requests and IDs, plus development requests and IDs. Run `python -m experiments.native_modality_v22.stability REVISIT OUTPUT` and then use learning.py old on Boat with v21 bank/dev.json, the result directory and a new output JSON.

## Free generation and privileged diagnostics

Freeze adapter digests first. Transfer balanced/gpu-public.json into I only now. It contains IDs and the four phrasings. The inference plan uses relative paths to the saved cells under full. The training-error command uses only the first 128 training tasks. Save predictions for all four forms of central conditions and W2 for the remaining controls. Run the separate repeated fit and reload on a fresh checkout using redo-plan.json and redo-infer.json.

```bash
python -m "$p.batch" "$P/infer-plan.json" "$I" "$O/predictions"
python -m "$p.batch" "$P/redo-plan.json" "$I" "$O/duplicate"
python -m "$p.batch" "$P/redo-infer.json" "$I" "$O/duplicate/output"
```

On Boat place the unmodified GPU outputs under gen, then run `python3 -m experiments.native_modality_v22.stages blind ROOT`. Commit the decision digest before supplying any privileged inputs. For the diagnostic jobs only, provide privileged.json in a separate directory D. This file contains conventional references, behavioral relations and graph targets. It contains no hidden input cases. Use a checkout containing diagnose.py.

```bash
python -m "$p.batch" "$P/oracle-plan.json" "$D" "$O/privileged"
python -m "$p.diagnose" "$O" "$I/gpu-public.json"
```

Transfer the diagnostic archive, verify all files by SHA-256, then perform scoring only on Boat. No reference action, correction, teacher or source string from the diagnostics can enter the original free run. Replay uses the original locked proposals. Published labels make future reruns retrospective.

For the additional identical-readout control, run `python -m experiments.native_modality_v22.ablate "$I/train" "$O/full/no_delta"` before free inference. Its weights belong with the fitted cells. Each LoRA right factor is checked for exact zero. This removes the adapter contribution while retaining the rest of the numerical interface. The full inference plan uses all four wordings, including for the larger text control. Reuse the same protected train, dev, probe and final projections for each rerun.
