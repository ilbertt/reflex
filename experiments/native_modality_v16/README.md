# Reflex 16 · a guest-owned workspace

Run a graphical guest under QEMU, create two numerical computations and keep the records, executable objects, background work and user choices on a dedicated virtual IDE disk. The guest has no network interface. It can restart without a host program reconstructing the workspace.

[Findings](REPORT.md) · [Recording](https://github.com/ilbertt/reflex/releases/download/native-modality-v16-evidence/workspace.mp4) · [Boot files and evidence](https://github.com/ilbertt/reflex/releases/tag/native-modality-v16-evidence) · [R16 specification](abi/README.md) · [Storage](storage/README.md)

![Recovered workspace](results/recovered.png)

## Boot in emulation

Keep the HP EliteDesk and its installed system untouched. Use only a new regular file in a trusted directory. Never pass a block device. These commands assume the experiment checkout, Python 3.11+, a graphical QEMU system x86-64 build and room for a 2 GiB VM. Use a remote graphical environment for the display. From the repository root run

```sh
git switch --detach native-modality-v16-evidence
v=experiments/native_modality_v16
url=https://github.com/ilbertt/reflex/releases/download/native-modality-v16-evidence
mkdir -p "$v/.runs/desk"
(cd "$v/.runs/desk" && curl -fsSLO "$url/reflex-v16.elf" && grep '  reflex-v16.elf$' ../../results/SHA256SUMS | sha256sum -c -)
python3 -m experiments.native_modality_v16.desktop "$v/.runs/desk/reflex-v16.elf" "$v/.runs/desk/mine.raw" --new
```

Type into the QEMU window with a US keyboard. Enter submits, Esc clears. The fixed shell supplies input, rows, report regions and the worker status strip. A compact guest readout chooses reductions, conditions, transformations and weights. Requests can fail. The UI shows one-based report buttons and zero-based command indices.

For the recorded workspace, download [workspace.raw](https://github.com/ilbertt/reflex/releases/download/native-modality-v16-evidence/workspace.raw), verify its hash and launch a copy in place of mine.raw, omitting `--new`. The loader accepts an exclusively owned, marked 4 MiB regular file. It does not interpret disk contents beyond checking that envelope. To boot via UEFI substitute [reflex-v16-uefi.img](https://github.com/ilbertt/reflex/releases/download/native-modality-v16-evidence/reflex-v16-uefi.img) for the ELF and add `--firmware /path/to/rom`. The boot drive stays read-only and separate from user storage.

## Try a new computation

These are received and paid cents plus a nonnegative cleared flag. The last column can be zero or nonzero. On an empty sheet enter

```text
/table 0 2 2 4
/row 0 860 55 1
/row 0 260 190 0
/row 0 90 115 2
/task 0 1 Sum the squares of the even amounts.
/admit 20
/task 1 0 Count how many entries are even.
/admit 3
/jobs
```

The two arguments after `/task` select the worker and zero-based column. Check the proposed four numeric fields and provide the intended return for the example 2, −3, 4, 0 with initial state 5. The first example gives 4 + 16 + 0 = 20. The second counts three even inputs. The guest tests your answer before installing. This one probe is weak evidence. Inspect results before committing. A and B should show **36100** and **3**. The first value is in squared cents, useful here as a verification example.

To add a live net report enter

```text
/plan Show live history of the running total of X minus Y across all rows.
/reply 15
/reply -11
/reply 11
/keep
/edit 1 310 175 0
/row 0 465 80 1
/policy Prioritize the first job.
/persist
```

Each `ASK15` requests a new running total for X, Y, KEY and ACC. Use an ASCII minus sign. The report changes from 850 to 915 to 1300 cents. After the row update the even-payment scan gives 6400. The independent integrated test acquires three leaves before creating its reports. This shortcut can also emit checked arithmetic directly on an empty catalog.

**Saving is explicit.** Wait for `DISK16 1 G 0 57416 0` with a positive generation G. Close QEMU, then run the same launch command without `--new`. Reboot mounts the disk automatically. `/previous` stages the prior complete generation in RAM. `/recover` reloads the newest one. `/persist` publishes the current workspace, including a staged rollback. Unsaved changes can be lost. Keep backups. CRC detects damage but cannot establish authorship.

| Control | Effect |
|---|---|
| `/disk`, `/jobs` | Inspect generations, workers, pending count and evidence counters |
| `/queue 0 20`, `/alarm 1 100` | Post 20 invocations or schedule one after 100 active scheduler ticks |
| `/pause`, `/batch 20`, `/resume` | Pause, step or resume the queues |
| `/policy Give both jobs an equal share.` | Request a change in relative service without clearing pending work |
| `/send 0 1` | Send a scalar result into the idle receiver's state and enqueue it |
| `/canceljob 0` | Cancel pending work and the alarm for A |
| `/report 1`, `/refresh`, `/undo` | Select report two, rerun it or swap versions |

The scan fields are reduction (sum/count/min/max), filter (all/positive/negative/zero/even), transform (identity/square/negate) and state (fresh/carry). Indices begin at zero. Stateful scans fold over the current **whole column on each invocation**. A pending item is a request to rescan current records. It does not retain historical row contents. Changing a task requires a clear queue and no alarm. Experimental `/cut` halts and `/fail` exhausts fuel deliberately. Use test media only.

## Replay on Boat

Use an anonymous checkout of the v16 tag. Install Git, curl, Ubuntu 24.04 Clang/LLD/LLVM 18, GCC with UBSan, mtools, Python 3.11+ with NumPy, FFmpeg, QEMU 8.2, SeaBIOS and OVMF. Set QEMU_ROM to a directory with edk2-x86_64-code.fd and edk2-i386-vars.fd linked to OVMF_CODE_4M.fd and OVMF_VARS_4M.fd. Use two new absolute output paths. The original evidence is a separate immutable input.

```sh
set -eu
v=experiments/native_modality_v16
d=/tmp/reflex16-new
r=/tmp/reflex16-reference
bash "$v/reproduce.sh" restore "$r"
bash "$v/reproduce.sh" inputs "$d"
bash "$v/reproduce.sh" check "$d"
bash "$v/reproduce.sh" score "$d" "$r/original"
bash "$v/reproduce.sh" build "$d"
bash "$v/reproduce.sh" system "$d"
bash "$v/reproduce.sh" demo "$d"
bash "$v/reproduce.sh" legacy "$d"
bash "$v/reproduce.sh" audit "$d" "$r/original"
cat "$d/receipt.json"
```

The public [manifest](results/SHA256SUMS) pins boot files and the research archive. The compact boot bundle reconstructs the large model region from the verified v11 release. The evidence archive contains the per-model vectors, generation diagnostics, hidden results, original disk images, guest traces, and sampled frames. It contains no pretrained checkpoint weights. Restore rejects a mismatched archive. The audit checks the outcomes and explicitly excludes volatile measurements. To regenerate media, use `python3 -m experiments.native_modality_v16.evidence "$d" "$r/original" /tmp/reflex16-media`. See [model pins and generation](study/TEXT.md) for a separate, optional GPU run on RunPod and [scoring](native/EVALUATION.md) for the frozen numerical pilot. The live guest never accesses those textual model outputs.
