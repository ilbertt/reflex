# Reflex 15 · working with a personal table

An 800 × 600 graphical guest with a keyboard, pointer, two editable reports and an explicit save. The application starts empty. A small neural policy reads a human request, ranks numerical programs, chooses a view and chooses when it runs. The guest checks three example answers before installation. It can decline a request. See the [measured comparison](REPORT.md), [design](ARCHITECTURE.md) and [hardware checklist](HARDWARE.md).

![Marked expenses in integer cents](results/expenses-07.png)

[Expense recording](https://github.com/ilbertt/reflex/releases/download/native-modality-v15-evidence/expenses.mp4) · [Garden recording](https://github.com/ilbertt/reflex/releases/download/native-modality-v15-evidence/garden.mp4) · [All boot and evidence files](https://github.com/ilbertt/reflex/releases/tag/native-modality-v15-evidence)

## Boot and use

Use a machine with Python 3.11+, a graphical QEMU system x86-64 build and room for a 2 GiB VM. The following commands run from the repository root in an environment with a display. The QEMU guest has no NIC. The launcher carries checkpoint bytes. It neither interprets the request nor computes reports.

```sh
git switch --detach native-modality-v15-evidence
url=https://github.com/ilbertt/reflex/releases/download/native-modality-v15-evidence
curl -fLO "$url/reflex-v15.elf"
grep '  reflex-v15.elf$' experiments/native_modality_v15/results/SHA256SUMS | sha256sum -c -
python3 -m experiments.native_modality_v15.desktop reflex-v15.elf my-sheet.bin
```

Use a new checkpoint path or a trusted v15 checkpoint. Type in the QEMU window with a US keyboard layout. Backspace edits a line and Esc clears it. Enter submits it. The shell uses short commands for the sheet and human language after `/plan`. For a quick start, enter the following lines one at a time. X is integer cents per item, Y is quantity and KEY is a nonnegative flag.

```text
/table 0 2 1 4
/row 0 1250 1 1
/row 0 375 2 0
/row 0 -125 1 1
/plan Total unit price times quantity for all expenses. Live history.
```

For `ASK15 X Y KEY ACC`, enter the next total given the four example numbers. The three answers for this request are below. Check the offered operation and view before using `/keep`. Use `/cancel` on any mismatch.

```text
/reply 32
/reply -14
/reply -9
/keep
```

The report should show **1875**. Click **Report 2** or type `/report 1`. Then try a second view.

```text
/plan Total unit price times quantity for marked expenses only. Live bar chart.
/reply 32
/reply -4
/reply -9
/keep
/row 0 225 2 1
```

The two reports now show **2325** and **1575**. In Report 2 request `/plan Total unit price times quantity for unmarked expenses only. Live number.` and answer 11, −14 and 3 with `/reply` each time. Use an ASCII minus sign. Confirm with `/keep` to see **750**. **Undo** swaps the two versions. **Run** recalculates. Clicking a row fills the edit prefix. Append three values and press Enter. `/edit 0 1000 1 1` replaces row zero. Use `/page 10` for the next ten rows. `/help15` lists the main controls.

Type `/save` in the guest. Wait for **Saved** in the launching terminal before closing the QEMU window. Launch again with the same path to restore. The launcher atomically replaces that file at each explicit save. A new path starts empty. There is no autosave or disk driver. Checkpoints contain readable data and prompts. CRC detects damage but does not authenticate the author. Keep private checkpoints outside Git.

The quick start uses fresh numerical arithmetic when the catalog is empty. The recorded demonstrations first **acquire** three separate operations through v14 synthesis and user examples. To inspect that state, download [expenses.bin](https://github.com/ilbertt/reflex/releases/download/native-modality-v15-evidence/expenses.bin) or [garden.bin](https://github.com/ilbertt/reflex/releases/download/native-modality-v15-evidence/garden.bin), verify its hash and pass a copy to the launcher. Try `/catalog`, `/use 2` and `/memory`. Report IDs on commands are zero-based. The screen numbers reports from one.

`OFFER` gives the inner and accumulator operations (0 plus, 1 minus, 2 times), two column indices and a gate (0 all, 1 marked, 2 unmarked). `VIEW15` gives number/bar/history (0/1/2), manual/on-change (0/1), and the two leaf slots (−1 means generated arithmetic). The accepted language is narrow. Try explicit column order and a clear filter. A fraction, arbitrary branch or third report is outside this version's grammar.

![Garden after cold restore and inclusion edit](results/garden-06.png)

## Independent reproduction

Use an anonymous checkout of the v15 tag. Python assertions must be enabled. Boat used Ubuntu 24.04 with Clang, LLD and LLVM 18, a C compiler, mtools, curl, Git and FFmpeg. RunPod used Ubuntu 22.04, Python 3.11, QEMU 6.2 TCG, SeaBIOS and OVMF. Set QEMU_ROM to a directory containing edk2-x86_64-code.fd and edk2-i386-vars.fd (links to OVMF_CODE_4M.fd and OVMF_VARS_4M.fd). Firmware tests copy the variables before use.

```sh
v=experiments/native_modality_v15
# Boat, fresh absolute output directories
bash "$v/reproduce.sh" restore /tmp/reference15
bash "$v/reproduce.sh" inputs /tmp/build15
bash "$v/reproduce.sh" build /tmp/build15
cmp "$v/results/images.json" /tmp/build15/images.json
```

Transfer images.json, reflex-v15-images.tar.gz and reflex-v15-mechanism.elf from the build directory to a new /tmp/live15 on RunPod. The unpack step downloads the public v11 base if needed, verifies its digest and reconstructs both production images without training. To download and reconstruct the released media directly, run `python3 -m experiments.native_modality_v15.assets restore --dest /tmp/live15` and add the [test-only fixture](https://github.com/ilbertt/reflex/releases/download/native-modality-v15-evidence/reflex-v15-mechanism.elf) and results/images.json.

```sh
# RunPod, same Git commit
export PYTHON=python3.11 QEMU_ROM=/root/fw
bash experiments/native_modality_v15/reproduce.sh unpack /tmp/live15
bash experiments/native_modality_v15/reproduce.sh live /tmp/live15
```

Return study/, demos/, images.json, safety.json, protection.json and fixture.json to a new Boat directory. Compare every non-clock study field, recomputed metrics and checkpoint bytes with `bash experiments/native_modality_v15/reproduce.sh audit /tmp/returned15 /tmp/reference15/original`. The two live product tests independently assert outcomes. They include keyboard timings that vary across runs. See [device-only tests](machine/DEVICES.md) for the separate UART-free probes. To reproduce media, set REFLEX_RECORD to the absolute live frames/ directory before the live run, transfer that directory too, copy layout.json from the build, then run `python3 -m experiments.native_modality_v15.publish /tmp/returned15 /tmp/media15` on Boat. The recordings sample the real framebuffer during typing and after events. Playback intervals are bounded between 100 ms and two seconds, including condensed boot waits. Use the raw timing records for performance.
