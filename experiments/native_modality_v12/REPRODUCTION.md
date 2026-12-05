# Reproduce the active-discovery experiment

From the experiment checkout, set a Python environment containing the v10/v11 dependencies and run the complete replay. Select a fresh output directory with several GiB available for temporary machine images and the private disposable checkpoint.

```bash
export REFLEX_V12_PYTHON=/absolute/path/to/venv/bin/python
export REFLEX_V12_OUTPUT=/absolute/path/to/new-replay
export REFLEX_V12_JOBS=2
bash experiments/native_modality_v12/reproduce.sh all
```

The harness verifies stored evidence against its release manifest and fetches missing files. It restores v10's frozen tensors and readouts, the original v11 baseline image, the complete v11/v12 research evidence, and both v12 boot assets. Downloaded evidence lives under the corresponding experiment's ignored `.runs` directory. The supplied output directory holds new results, including the serial cast and process-local timings. If omitted, it uses an ephemeral output folder. The direct/UEFI source builds, temporary writable OVMF variable store and local machine-migration copy use scratch storage.

| Mode | Work performed |
| --- | --- |
| `restore` | Verify or restore all versioned research evidence and boot assets |
| `host` | Validate both pre-registration file manifests and historical splits, recompute v10 candidate experiments and numerical mechanism regressions, parse all raw stored stock textual generations, rerun paired selection and bounded SMT verification |
| `source` | Fetch and hash the pinned original stock Qwen, rerun the English textual generation with the recorded seeds, then complete the host replay |
| `guest` | Rebuild and compare the direct ELF, execute fixture and protection tests, repeat all seven guest policy arms, paired control summaries, actual proof probes, notebook cohorts, direct sealed demonstrations and checkpoint recovery |
| `firmware` | Build the firmware-layout ELF and complete raw disk, compare with the decompressed publication byte for byte, measure the ELF layout, execute the 55-step composition notebook under OVMF |
| `all` | Run host, guest and firmware checks, compare the complete notebook aggregate and rederive release metrics |

The four stock text proposals (one greedy, three seeded samples) receive the same answer interface as the corresponding native comparison. In host and all mode, the raw source-generated expressions are reparsed with the original v10 grammar before selection is recomputed. Source mode loads the pinned model revision and regenerates the source samples on the recorded MPS backend. `REFLEX_V12_SOURCE` can point at an already verified model directory. `REFLEX_V12_TORCH_DEVICE` can request a different PyTorch device, whose stochastic sampling can produce different tokens despite matching seeds.

The machine replays distinguish 0 and 1, which use the *public v11 executable*, from 2 through 6, which use a freshly built v12 executable. A complete run evaluates every primary and transfer request for each mode and compares all ordered numerical candidates, questions, answers, statuses and guest outcomes. The supplementary solver points are executed in the protected guest. Notebook comparisons include all four memory conditions and actual checks of source operations, retained data and state. The ELF symbol and UART audit checks the numerical path. A separate 65-call timing sample rechecks stable execution without fresh inference, and the OVMF replay exercises the recorded RAM grid. Final machine verification includes the complete fixed human serial transcripts. The host offers no model or inference service to the serial demo, runs Python without site packages for these fixed-input boots, and starts QEMU with its network disabled.

Use Python 3.11+ with NumPy, safetensors, Transformers and PyTorch. The historical corpus and native-readout paths use these existing research dependencies. The SMT executable is Z3. The captured source builds used Homebrew LLVM, LLD and llvm-objcopy; for a byte-for-byte image use the recorded toolchain in the hardware and release notes. The native search regressions require Clang. A local QEMU distribution with its x86 system executable and x86 UEFI files, mtools, zstd and curl complete the machine toolchain. Point `REFLEX_V12_OVMF` to the directory containing `edk2-x86_64-code.fd` and `edk2-i386-vars.fd`; the default is the Homebrew QEMU share directory on Mac. A locally restored pinned Limine loader and license can be supplied using `REFLEX_V12_LIMINE`. Set `REFLEX_V12_JOBS` to 1, 2 or 3 for the local QEMU shard count. The direct and UEFI images are ordinary files.

A new host clock, TSC calibration and migration SHA can vary. The checkpoint comparison verifies its recorded cryptographic digest format, the actual nonempty newly created file and all serialized semantic state. Snapshot checks ensure the initial machine process terminated and a new process resumed computation, preserved both data collections and executed the expected event without inference.
