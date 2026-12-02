# Zero-App Workbench

A new workbench directory has an empty application inventory. A natural-language request goes to the native model. Its integer sequence goes directly into the RABI linker and the bounded kernel. Each installation gets a private capability, executable, pixel surface and persistent arena. The runtime has no calculator, brush or file-manager dispatcher. Those three applications appear only in the offline curriculum and the evaluation harness.

## Run

Build the v0 encoder and v1 bridge and use the v3 Python environment. From the v3 directory, start the interactive console in tmux:

```bash
tmux new-session -s reflex-workbench 'python workbench/console.py --root .runs/my-desk --backbone /tmp/reflex-v1/qwen --adapter /path/to/selected.safetensors --binder adapters/binder.safetensors --patch-adapter adapters/observed-block-42.safetensors'
```

Type `apps` to see the initial inventory. Enter `new REQUEST` with a complete description of the application. `input 5 7` sets the exact two input words as an explicitly human input transaction. `event 16 24 11 65` supplies the Action key, pointer position (24,11) and ASCII A for one frame. `inspect` displays the structured input words and revision. `read 32 4` returns the bytes at arena offset 32. Use `text 256 32` to display printable ASCII from the selected memory span. `png screen.png` saves the exact RGB view of the current guest framebuffer.

`inspect-model Read A.` asks the numerical read model to choose and inspect a field. Its receipt pins the active application and revision for the next edit. `modify Set A to 137.` invokes the trained value selector and uses its numerical operation, destination and request-local integer handle. The console logs the receipt. An operator can also request `patch 1 REQUEST`. The current block's numerical IDs go into the constructor's input, and that model generates a new numerical program. The runtime extracts the user-selected stable block, validates it against the current executable in an isolated frame, and commits only that block with a pinned revision. The other blocks, arena and canvas stay intact. Without `--patch-adapter` the constructor also supplies patch proposals. Passing the supplementary observed-block adapter uses the model trained on 72 state-conditioned transitions. Structural validation can accept a program with incorrect behavior. `rollback` restores the latest saved control transaction, including its state snapshot.

For general-purpose persistent media, `volume-create 1024` allocates a zeroed 1 KiB block volume, and `mount 1 128` grants the active app access at arena byte 128. `volume-read 1 0 32` inspects the first 32 volume bytes through the operator's capability. Volumes range from 1 to 4,096 bytes with 32 volumes per workbench. A second authorized application can mount the same volume. Every frame refreshes the mapping under a database transaction, and changed bytes publish with the successful frame. A worker fault leaves both the application's state and volume revision intact. Each application has one fixed mapping. Control rollback restores the application's private snapshot. Committed media writes have independent revisions. The next frame refreshes external media from its latest committed revision.

A process without any model arguments can open its original database and run another frame:

```bash
python workbench/console.py --root .runs/my-desk --resume 1 --event 16 26 11 0
```

The database and application tickets are local capabilities. Generated record directories are separate, and the demonstration omits reusable tickets.

## Measured demonstration

```bash
python workbench/build.py --out .runs/workbench.jsonl
python workbench/demo.py --corpus .runs/workbench.jsonl --backbone /tmp/reflex-v1/qwen \
  --adapter /path/to/selected.safetensors --binder /path/to/binder.safetensors --out .runs/workbench-live
python workbench/replay.py --corpus .runs/workbench.jsonl --out .runs/workbench-live
```

The six fixed requests cover one held-out and one training prompt per category. Every creation is a fresh, constrained native generation. The report retains failed generations and linked programs that fail hidden checks. It attempts personalization only on verified creations. The separate v1 numerical reader inspects A, the v3 selector emits a fresh typed transaction, and a model-free process resumes the installed application. A stale retry, field preservation, pre/post framebuffer screenshots and complete state hashes are recorded where reached. The numeric value requested for the brush is 16711935, and other apps use 137. A successful calculator also receives one fresh request to change its formula by replacing executable block 1. The patch attempt enters the denominator before model inference. A successful modification requires kernel application, preservation of state and pixels, an independent behavioral pass, and a verified resumed frame. Refusals, exceptions and rolled-back patches count as failed attempts. Capability checks and instruction-type checks alone cannot prove a formula.

A fresh live record includes the original request, all emitted IDs, measured neural forward calls, neural generation wall time, kernel installation time and separate frame-worker time. When a drawing program succeeds, `drawing.gif` records 48 actual workbench framebuffer frames. The first stroke uses visible blue ink and subsequent points follow the requested personalization. Saved streams and offline reference images are inputs only to the explicitly named replay and verification scripts. Replay installs archived IDs in a new disposable kernel. It reauthorizes the saved edit choices against a fresh identical request scope, verifies versions and transactions, reruns frames and checks actual screenshot pixels. It does not reload the model.

## Application contract

- **Calculator.** The guest reads A/B and writes its arithmetic result to the requested word and pixel. For a product law, editing A changes its multiplier. The block-edit test instead requests a new formula while retaining the existing application instance.
- **Drawing.** Each guest chooses its key gate and mark operation. The footprint is one pixel. Editing the input ink changes subsequent marks. Guest execution retains existing pixels between events.
- **Storage manager.** The guest defines a fixed table of two, four or eight eight-byte records in a sandboxed byte volume mapped into its arena. Each consists of a 32-bit name and four-byte contents. The guest selects a slot from the pointer index, creates or replaces a record from A/B, lists directory names along the top row, and publishes the selected contents at byte 32. The training manager renames records, and held-out variants erase or swap words. For example, an operator can supply little-endian ASCII tags for four-character names. This is a bounded word-file format. Only an application granted access to the same volume sees the directory. There is no host filesystem mount, pathname traversal or assumed conventional OS file API.

The 53 executable curriculum images are distinct. All variants of each transition law stay together in one split. Test programs in this workbench panel reuse the category-level layout and event conventions of the training panel. They measure new laws within those categories. The distinct unfamiliar-family and composition comparisons belong to the separate model benchmark. Each reference was linked from numerical IDs and assembled independently, then executed for 24 frames per encoding against a Python law that checks all 65,536 arena bytes and 76,800 framebuffer bytes after each event. Random initial state, random nonzero pixels, wraparound, repeated marks, named-slot operations and blank-executable controls test behavior beyond linking.

## Mechanisms and policies

| Layer | Responsibility |
|---|---|
| Trusted isolation | Existing RABI linker, executable bounds, per-app capability, revision checks, mapped permissions, arena and framebuffer bounds, frame fuel, worker timeout, application/database quotas, validation and one-deep transaction rollback. |
| Hardware-specific mechanisms | x86-64 register and memory mapping in Unicorn, 160×120 BGRX pixels, little-endian words, stable numerical block handles. All timing here measures this emulated environment. |
| General primitives | Allocate or grant a bounded persistent byte volume, allocate a bounded private arena at creation (`--capacity`), execute or patch numerical code, read state, present pixels, access a millisecond tick, consume keys, receive a numeric pointer and ASCII code. The optional initial 5×7 glyph atlas begins at byte 61440 in a sufficiently large arena. Each ASCII letter A–Z or digit 0–9 occupies eight row bytes whose low five bits encode the dots. A guest can render glyphs through ordinary reads and pixel writes. |
| Host presentation and dispatch policies | The console converts a validated (x,y) to a linear pixel index stored at byte 8 and delivers the ASCII key code at byte 12. Delivery and the frame share one revision-checked database transaction. Tick progression is the existing fixed 60 Hz frame clock. The operator chooses which installed app receives each event. ASCII display, screenshot export and the invocation UI are host views. |
| Guest policies | Formula choice, state layout inside the arena, brush location/color/blending, file naming, slot selection, payload interpretation, directory listing and event responses are emitted as native instructions. Each application manages its own arena beyond the input mailbox. |

SQLite and its host filesystem provide persistence for applications and separately capability-granted block volumes. The numerical worker has no access to the database or host filesystem. The next small OS-policy experiment would grant one directory arena to an application and compare two learned allocation/organization policies on new create/read/move traces while keeping byte quotas, transaction commits and capabilities trusted.
