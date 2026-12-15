# Repeating GPU trials and transfers

Use RunPod with PyTorch 2.4.1 CUDA 12.4, Python 3.11, transformers 4.51.3, accelerate 1.6.0, huggingface-hub 0.36.2 and safetensors. Export no service keys. Use a fresh staging directory, a trusted SSH connection to one secure GPU, and a strict stop time. The original A40 had 46,068 MiB reported by the driver and 55 GB of temporary disk. Record the cost of storage. All model IDs, revisions and commands are in [gpu.sh](gpu.sh). The original source for fitting and inference was fd50cce. The separate later public checkout reloaded this exact adapter and repeated the fit. The stages below reproduce the numerical work. They cannot restore blindness now that the panel is public.

## Isolation and stage order

On Boat, run [pilot.sh](pilot.sh) with a new output directory. This includes the panel steward, the first thousand programs and tests. Use the full [replay](reproduce.sh) for a checked run with evidence. For a new training experiment before GPU provisioning, set d to the absolute Boat experiment directory, then run in tmux from the checkout root.

```bash
p=experiments.native_modality_v21
python3 -m "$p.corpus" make "$d/pilot/blocklist.json" "$d/bank" 100000 3
python3 -m "$p.corpus" split "$d/bank" 4000
python3 -m "$p.audit" "$d/bank" "$d/pilot/sealed" "$d/overlap.json"
python3 -m "$p.inputs" project "$d/bank" "$d/pilot/sealed/public.json" "$d/project"
```

Use a separate model checkout without the panel, evidence or guest witnesses. The original readout is available from commit fd50cce. Copy the current gpu.sh to that version if necessary. Transfer only project/train to the GPU under the input root i. Do not transfer either wording of the final requests yet. Let o be a new GPU output root. On the GPU set v to experiments/native_modality_v21. Run each stage using `bash "$v/gpu.sh" STAGE "$i" "$o"` inside tmux. Monitor exit status and preserve every stage's outputs. No test-selected checkpoint is permitted.

1. Run **pilot** for the two four-example numerical pilots and the three 600-step development objectives. Transfer development to Boat. Run `python3 -m "$p.feedback" select "$d/bank/dev.json" "$d/development" "$d/selection.json"` and verify the result against the frozen choice. Use the same seeds, final checkpoints and task counts.
2. Run **fit** for the 17 trials and the additional medium backbone. Transfer full and midfit to Boat. Collect primary failures using `python3 -m "$p.feedback" train "$d/bank/dev.json" "$d/full/wide-4000-21/development.json" "$d/development-errors"`. Run `python3 -m "$p.repair_data" "$d"` to pool the six paired 4k fits. Confirm that every included trajectory comes from an actual public failure. Only more_errors/errors.json goes to the input root on RunPod.
3. Run **repair** and commit all parameter hashes. Only now transfer project/request and project/paraphrase, comprising IDs and a single prompt each, under i. Run **direct**. Copy request, paraphrase and medium_native back to Boat.
4. On Boat, compute the public signal with `python3 -m "$p.feedback" public "$d/pilot/sealed/public.json" "$d/request/wide-4000-21.json" "$d/observed"`. Transfer only observed/observations.json into i/request. Run **correct** on RunPod. Run **controls** with the archived v20 high256-20.safetensors under i. Its digest must be db1e2ba68bfa22b363f93028ab7c5055b324bb17828f30673afa0a92c484ab12. The model archive is named models20.tgz in the [v20 release](https://github.com/ilbertt/reflex/releases/tag/native-modality-v20-evidence).
5. Run **repeat** in a fresh public checkout against the same input root and original frozen head. The new fit and scoring directories must not exist. The shared GPU and model cache make this a repeatability test. Preserve public predictions and adapter hashes even if they differ. Verify transfers before terminating the GPU.
6. Use [stages.sh](stages.sh) on Boat with absolute root d and stages search, baseline, lock and score in order. The CPU requires the guest summary under g21 for the final aggregate. The replay script demonstrates the layout. Compare every decision against the archived record before claiming reproduction. Keep all intermediary files outside Git.

## Interpretation

The small pretrained encoder, intermediate source features, request states and matrices come from pinned checkpoints or the recorded fits. The controllers never use a language decoder during numerical prediction. Text generation is an explicit offline diagnostic. The guest is an independently trained CPU student. The GPU files cannot be installed directly into that student.
