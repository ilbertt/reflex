# Reproduction

Run from a fresh clone of the experiment branch. Use the same LLVM/LLD and mtools versions as the image release for byte-exact image rebuilding. The published macOS toolchain uses Homebrew LLVM and LLD 23.1.5, mtools 4.0.50, QEMU with its x86 UEFI firmware, zstd and Z3. Set `REFLEX_V11_OVMF` to a directory containing `edk2-x86_64-code.fd` and `edk2-i386-vars.fd`. The harness copies the variable store before booting. Python 3.11+ with NumPy and safetensors is required for the native host study. The optional encoder/source replay also requires the repository's v7/v9 model dependencies, PyTorch and Transformers. The public restore verifies the v10 evidence, quantized tensors, v11 release evidence, direct ELF and compressed UEFI disk using the tracked SHA-256 manifests.

```bash
export REFLEX_V11_PYTHON=/absolute/path/to/venv/bin/python
export REFLEX_V11_OUTPUT=/absolute/path/to/fresh-replay
bash experiments/native_modality_v11/reproduce.sh all
```

The default uses two QEMU workers. `REFLEX_V11_JOBS=1` runs them serially. Boot media and evidence remain under each experiment's ignored `.runs` directory. Fresh receipts, regenerated transcripts, benchmark records, UART recording and timings go under `REFLEX_V11_OUTPUT`; use a new directory separate from the released evidence. Temporary build objects, read-only media copies and the ephemeral local VM checkpoint are removed at exit. Keep several GiB available beyond the restored research evidence. The network is used for fetching public artifacts and the pinned Limine loader. The demonstration uses a fixed script, the image and a network-disabled QEMU.

| Mode | Checks |
| --- | --- |
| restore | Download missing archives, recover v10 model tensors, verify existing files and releases |
| host | Recompute split audit, historical candidate provenance and search/overflow/sequence ablation, fresh native-readout comparisons, all textual versus native selectors and SMT claims using the archived source features and raw textual candidates |
| guest | Rebuild and compare the direct ELF, run fixture and protected checks, reproduce every primary and numerical-confirmation interaction, semantic comparisons, preference corrections, checkpoint recovery, latency sample and the sealed disconnected terminal demo |
| firmware | Rebuild the firmware ELF and GPT/FAT image, byte-compare it to the decompressed public asset, compare ELF sections, replay the sealed demo under OVMF and exercise the RAM grid |
| all | Run host, guest and firmware checks and verify aggregate metrics |
| source | Fetch/hash the pinned stock Qwen revision and historical typed compact model, regenerate the native feature bank, repeat the four seeded stock textual generations per prompt, then run all host comparisons |
| trials | Record each individual guest candidate trial and compare inputs, outputs, overflow and state isolation to the complete detailed archive |

To avoid new downloads for source inference, `REFLEX_V11_SOURCE` may point to a complete locally cached copy of the exact source model. The recorded stock sampling used Apple's MPS backend. The default `REFLEX_V11_TORCH_DEVICE=mps` reproduces this backend. Other devices may yield different stochastic samples even with identical seeds. The restored textual record can be replayed and assessed on the CPU in host mode. `REFLEX_V11_LIMINE` may point to a directory containing the pinned `BOOTX64.EFI` and license. Otherwise the packager acquires them and verifies the loader hash.

Semantic replay checks preserve numerical rows, branch provenance, programs, questions, typed answers, confirmed installations, protected invocations, invalidations, rollback, timer effects and concrete counterexamples. A new search timing sample and VM clock calibration are allowed to vary. SAT witnesses are checked in the independent integer evaluator. Previously proved equivalences must return UNSAT again. The supplementary challenge compares the original external extra-confirmation protocol to questions now proposed by the guest. The full primary replay uses the original default session policy.
