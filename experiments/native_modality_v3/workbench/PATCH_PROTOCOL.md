# Observed-block continuation

This single-seed supplementary test is frozen before training a patch adapter or viewing its outputs. The original creation study, its demo, and its selection rules remain separate.

1. Use only the 45 primary workbench **training** programs. Build ordered pairs within an identical application layout (calculator result word/pixel, drawing button or file directory size/offset). Keep a pair only when exactly one stable block differs, every other block is byte-identical, and the handle sets match. The model generates a complete numerical candidate. The existing kernel replaces only the requested block.
2. Hold out the entire bidirectional product/sum and difference/OR calculator transitions across all variants, the entire bidirectional toggle/paint brush transition and all four-slot rename-key changes. The fixed eight requests in `patch_pairs.py` test two layouts each for product→sum, difference→OR and toggle→paint, plus four-slot rename Left→Right and Right→Left. The target and source programs were seen individually during primary creation training. This benchmark measures unseen **edit transitions** among familiar programs.
3. Start from the primary validation-selected native adapter, retaining its exact numerical anchors and learned tensors. Fit 200 updates with fresh AdamW (attention LoRA LR 0.0001, native rows LR 0.001, weight decay 0.01, gradient clipping 1), four distinct training pairs per update and sampler seed 42. Every input starts with the native BEGIN row and the complete observed source block IDs, followed by the normal prompt encoding and response boundary. Use the same input convention as live patching. Three examples per batch receive relative edit instructions and one receives the full target creation prompt. Train on the complete native response. Use step 200 without model selection.
4. Greedily test the unchanged base and adapted model on the same eight relative requests, each capped at 384 model calls. Each reference source is explicitly installed as an offline fixture and stepped before patching. A pass requires application, exact state/framebuffer preservation, independent full-behavior verification on additional input sequences, a correctly resumed frame and no rollback. Keep the entire patch output or failure receipt. Counts are paired descriptive results.
5. Separately install a **fresh model generation** for the familiar product calculator and request the withheld change to sum. The creation model is declared by the lead and recorded separately from the trained patcher. Verify creation, mutate the running application through the model-generated replacement block, and test the actual resumed formula. A failed fresh creation ends the live attempt. Never install a fixture into this path.

The paired comparison measures observed-block adaptation plus extra training. Two source layouts share the same relative instruction. A single correct result cannot establish that the model used its observed source causally. Both the baseline and adapted model receive identical observations and requests.

## Reproduction

From the v3 directory on the prepared GPU, supply the already selected bundled primary adapter. The optional creator argument identifies a separately declared creation adapter used only for the fresh product installation; the default is the original selected primary adapter.

```bash
python workbench/patch_study.py run --backbone /tmp/reflex-v1/qwen \
  --corpus .runs/combined.jsonl --adapter /path/to/selected.safetensors \
  --out results/patch-study --export adapters/observed-block-42.safetensors \
  --checkpoint-dir /tmp/reflex-v3/observed-block-42
python workbench/patch_study.py replay --corpus .runs/combined.jsonl --out results/patch-study
```

All output locations must be fresh. The training trace records sampler choices, target token counts, elapsed optimization time and GPU peak memory. Baseline/adapted directories each store eight measured requests, actual outputs, kernel observations and applied/rolled-back results. The live directory records the separate creation, actual returned values, screenshots, and a model-free continuation on verified patch success. The replay command performs no neural inference and supplies each archived numerical stream to a disposable kernel. Only the two formally labelled benchmark arms use offline reference source programs.
