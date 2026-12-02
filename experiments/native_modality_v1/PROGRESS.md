# Native modality v1 handoff

Completed on December 2, 2026 on `experiment/native-modality-v1`, based on ABI milestone `7a6cb34eb233`. The implementation and primary results were committed at `a1ccb318af11`. [Run instructions](README.md) · [Report](REPORT.md) · [Metrics](results/metrics.json)

The original RTX 3090 study trained matched Qwen assembly and native adapters. The 400-step models passed 25/30 and 24/30 systematic tests respectively. Both scored 0/18 on the held-out reaction-game family. The 700-step description-augmented native model passed three of six handwritten challenges and 0/8 on the independent audit. The saved input-counter demo regenerated an executable distinct from the reference and every training image and passed 192 extra frames. [Counter verification](results/human-demo/verification.json)

Two ordinary-CUDA runs with the same seed produced different trained weights. On December 2 we trained two new 100-step processes per arm with deterministic kernels and math attention. The two runs on the RTX A4500 matched across every parameter byte, optimizer and sampler state, per-step losses and gradients, and 24 generated ID sequences and execution outcomes per arm. Assembly passed 15/24 and native passed 5/24. This comparison tests repeatability on one hardware/software configuration. [Ordinary runs](results/reproduction/pilot-comparison.json) · [Deterministic runs](results/reproduction/deterministic-comparison.json)

All three native deployment adapters include their fixed BF16 anchor tables. Each reproduced the original and archived numerical commands with tokenizer loading and mnemonic reconstruction blocked during model construction. The clean Linux run rebuilt both Rust components, passed the full test suite, replayed recorded output, regenerated both terminal applications, and exercised the live edit. [Export checks](results/reproduction/exports.json) · [Linux verification](results/reproduction/clean-linux.txt)

All 19 original resumable checkpoints and four deterministic retraining checkpoints are preserved locally. Their archives are under `.runs/`; the five portable inference adapters are in Git. [Checkpoint locations and hashes](adapters/README.md)

Both experiment Pods were deleted. Final inventory showed zero Pods, network volumes and global volumes. The December 1 posted charge was $0.336253. The December 2 estimated charge was $0.095139, pending provider billing at teardown. Estimated total was $0.431393 of the authorized $5. [Infrastructure record](results/infrastructure.json)
