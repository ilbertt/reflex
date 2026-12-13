# Replaying the v14 study

The frozen [protocol](PROTOCOL.md) covers the questions, comparisons and exclusions. Each budget schedules 160 discovery sessions (16 cases with one A and three each of B/C/D), 36 sequences and 36 additional restart boots. The 856 requests include 480 prerequisites, 160 discovery targets and 216 longitudinal stages. Results from scoring an old trace and executing the guest again are separate evidence.

## Environment

Use a clean checkout with Git's versioned size hooks enabled. Run the commands inside monitored tmux sessions. Run `tmux capture-pane -pt NAME` to inspect one. Use the same revision on each host. The scripts use an ordinary filesystem directory, no disk device or system firmware changes. Generated evidence belongs outside Git.

* Build and verification use Linux x86-64, Python 3.11 or later with assertions enabled, Bash, cc, clang, lld, llvm-objcopy, llvm-nm, mtools and curl. Use the Ubuntu 24.04 clang/LLVM 18 toolchain for byte comparisons. The refit additionally needs NumPy and SafeTensors. Set `REFLEX_V14_PYTHON` to the desired interpreter. Fitting limits BLAS to one thread. Keep CPU, BLAS dispatch and package versions matched for exact reproduction.
* Live collection uses the same checkout, standard-library Python 3.11 or later, QEMU with x86-64 TCG, OVMF, procps and Bash. No GPU runtime is needed to emulate the guest. The workstation acts as a serial terminal and storage transport. Search, inference and computation run in the guest. QEMU networking is disabled.
* Choose a fresh `REFLEX_V14_OUTPUT` directory. The default is `experiments/native_modality_v14/.runs/replay` under the repository root. Existing raw live directories are preserved. To run another live comparison use a different output path. Custom paths should be absolute. When transferring results between hosts keep the subdirectory names intact.

## Commands

From the repository root on the build host run

```bash
git config core.hooksPath .githooks
v=experiments/native_modality_v14
bash "$v/reproduce.sh" restore
bash "$v/reproduce.sh" host
```

**Restore** uses the v10–14 manifests to check or download the historical evidence. It recovers the v11 ELF, verifies the shared weights, extracts the v10 q8 weights and vocabulary, and reconstructs both v14 images under `.runs/release`. Set `REFLEX_V14_STORE` to reuse a local archive object directory. The v14 manifest and image metadata are under `results/`. Restore retains its input paths in the checkout. The host can download the pinned Limine loader on first firmware build or read it from `REFLEX_V14_LIMINE`.

**Host** runs numerical and statistical unit tests and the independent C table test. It checks frozen file hashes, historical exclusions and archived weights, refits all six models, checks the ranker readout and reconstructs every study receipt from UART. It compares all five training artifacts byte for byte and rebuilds direct, fixture and UEFI images for exact comparison. It checks both sealed workflows and audits their numerical provenance against the rebuilt kernels. The fixture has a separate image and uses fixed test proposals. It never supplies study or workspace executions.

If reproducing the fit on a different CPU or BLAS implementation, preserve any failed comparison. To test the released policy independently run host again with `REFLEX_V14_SKIP_TRAIN=1` and a new output directory. That mode still verifies the archived tensors, exclusions, readouts, guest images and study. It makes no claim to a matching refit. There is no tolerance for a changed released header, guest image or execution transcript.

On the live host run

```bash
v=experiments/native_modality_v14
export REFLEX_V14_JOBS=6
bash "$v/reproduce.sh" live
```

**Live** needs only the repository and these inputs from restore. They can come from the build host.

| Directory relative to v14 | Files |
|---|---|
| `.runs/release` | `reflex-v14.elf`, `reflex-v14-uefi.img` |
| `.runs/evidence/machine` | `reflex-v14-mechanism.elf` |
| `.runs/evidence/machine/scripts` | `expenses.script.json`, `inventory.script.json` |

Set `REFLEX_V14_RELEASE` or `REFLEX_V14_EVIDENCE` on this host for alternative roots. The default OVMF location is `/usr/share/OVMF`. The script recognizes the pair `OVMF_CODE_4M.fd` and `OVMF_VARS_4M.fd` there and stages symlinks for QEMU. Alternatively set `REFLEX_V14_OVMF` to a directory with `edk2-x86_64-code.fd` and `edk2-i386-vars.fd`. Firmware test boots copy the variable template to a temporary file. Each expenses or inventory workflow uses two independent emulator processes for direct boot and another two for UEFI. The second process receives the first guest's exact saved bytes. The fixed human inputs contain requests, terminal operations, answers and confirmations. The guest generates its own numerical candidates on each first boot.

The execution-limit study defaults to six workers. Direct guests use 768 MiB each and serial firmware runs use 2048 MiB. Allow additional memory for the host and avoid unrelated CPU workloads. The active-time study runs after every worker exits, with one trial at a time and sampled process and clock checks. A failed trial preserves an error receipt and aborts that shard. The host rejects incomplete panels. Do not copy a prior successful transcript over a failure.

Transfer only `machine/`, `guidance/` and `study/` from the live output into the build host's replay output alongside `host/`. Keep the published evidence directory unchanged. On the build host run

```bash
bash experiments/native_modality_v14/reproduce.sh verify
```

**Verify** scores the new study independently, checks historical queues, both sealed workflows, native symbols and protection receipts, then compares the published and new sessions. It uses the build from `$REFLEX_V14_OUTPUT/host/build`. Set `REFLEX_V14_BUILD` if that directory lives elsewhere. `comparison.json` reports execution-limited matches and per-transaction timing differences. Both host and verify also check the published metrics against the restored evidence. Fresh research metrics are in the replay output's `study/summary.json` with per-case detail in `study/detail.json.gz`.


## Reading the evidence

Each raw receipt records ordered, bidirectional UART messages with monotonic timestamps, the launch command, process IDs, boot calibration and image SHA-256. The report reissues every expected command against the transcript, verifies restored bytes and object metadata, and evaluates every admitted program using independent checked arithmetic. This includes operands, available callees and their isolated state. Guest holdout probes send inputs with no expected output after confirmation. The driver cannot return any proposed graph, ranking or repair to the guest. Finite tests cannot establish universal correctness.

An execution comparison requires identical admissions, graph rows, questions, selected outcomes, charged work, native probes and persisted bytes. It ignores timing, boot calibration, PID and host paths. Timed runs can change both timing and outcome. They remain in the denominator, with changes listed in `comparison.json`. The untraced study counts guest executions and proposals. It does not record every internal callback.

Within each budget's metrics, read the fields as follows.

* `discovery.arms` separates acquisition costs and per-slot successes from the final transaction. In `target`, `correct` is marginal and `end_to_end` requires all three prerequisite successes. For linked goals, output ancestry must include the established square slot. `behavioral_exposure` also counts correct numerical outputs without this ancestry. `E_union` assumes perfect selection among admissions across treatments for a seed. `full_exposed` additionally requires successful setup. The union pools work and cannot establish reachability under one arm's cap.
* `memory.arms` reports each stage separately. A rejected edit leaves previous bindings in force. The next request still uses the frozen intended rule. `prior_match` checks earlier executable objects against the new goal before discovery. `reused_two_correct` requires both leaves to occur in the selected output's dataflow and all numerical tests to pass. Exact cache retrieval has a separate `reused` count. Regression covers retained earlier contracts after transfer. Reports distinguish missing prior objects from failed rechecks. Snapshot size includes a four-byte CRC trailer and reserved workspace capacity. Per-stage compiled byte and row counts measure actual growth.
* `total` counters sum over all attempts. Divide by the stated denominator for per-request work. Policy scores count evaluations of search options. Compact passes are separate program generation work. Execution charges count primitive guest evaluations, including second-step probes. Callbacks have different units. Head and policy time overlap generation time. Active time excludes time awaiting user input and UART time includes automatic replies. Both measures omit boot and post-commit probes.
* `discovery.contrasts.C-B.end_to_end` and `memory.contrasts.guided vs guided-fresh.final` carry the four Holm-adjusted primary tests across budgets. Positive differences favor the first arm. The paired counts list discordant case IDs and seed indices. Small panel size limits inferential power even if all six sequence differences favor the same arm. Wilson intervals describe observed fractions only.

For a separate diagnostic capture, run the guest module in an empty directory with the following options. Tracing adds many UART messages and changes timing. Never mix traced cases into the primary data.

```bash
pkg=experiments.native_modality_v14.study
python3 -m "$pkg.guest" --image "$v/.runs/release/reflex-v14.elf" \
    --out "$v/.runs/trace" --budget exec --only 01a.C.0 --trace 1
```

The reference build uses Ubuntu 24.04 x86-64, Python 3.12.3, NumPy 2.5.5, SafeTensors 0.8.0, clang/LLVM/LLD 18.1.3, mtools 4.0.43 and Z3 5.3.3. The historical data path imports PyTorch 2.15.0+cpu and Transformers 5.27.1. The reference guest runs under QEMU 8.2.2. For the live phase, install the Ubuntu qemu-system-x86, seabios, ipxe-qemu, ovmf, python3-numpy and procps packages. Run the fixed snapshot workload with the supplied profile driver. Host and verification modes also generate scalar solver certificates in the output study folder. The original recorded solver and transient timing outcomes remain available for comparison.
