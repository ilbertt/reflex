# Interactive Reflex terminal

From the v2 directory, start the terminal with the pinned Qwen backbone and an exported native v2 adapter. The prompt accepts arbitrary application requests. The default editor is the trained v1 state-edit adapter. This example authorizes the four-byte arena word A at offset 0.

```bash
python interactive/console.py --backbone "$BACKBONE" --adapter "$NATIVE_ADAPTER" \
  --db .runs/personal.sqlite --artifact-dir .runs/personal --a 1 --b 3 --grant-word 0
```

```text
new Draw a 16 by 8 mathematical tile at the top left. For each (x,y) let v be x plus y, then add A. Set the pixel to (v & 3) times 0x335511.
step 0
pixel 0 0
inspect Read A.
modify Set A to 7.
step 0
pixel 0 0
quit
```

Each `new` request invokes the constructor and sends its generated integer IDs to the Rust linker and persistent kernel. Running the example generates a fresh attempt. Successful construction establishes ABI validity. The pixels and execution records show the resulting behavior. A model can generate a different program from the one requested.

`inspect` invokes the editor to generate a numerical READ and reports the decoded field, returned value and pinned revision. For `modify`, the editor receives the generated READ IDs and the returned word as a numerical prefix to the user's request. It generates a numerical WRITE. The terminal checks the operation type, word address and observed revision before asking the kernel to apply it. The creation-time grant bounds the permitted write. Inspect again after stepping, switching programs, or attempting a modification. You can also type the first creation request, or the subsequent modification request, without a command prefix.

The terminal prints the session directory and private ticket path. Keep the ticket with the original database. `attempt.json` contains every completed or rejected generation, `controls.jsonl` contains the inspection and modification outcomes, and `frames.jsonl` contains the kernel observations. To run the application again without either model, pass the ticket printed at installation.

```bash
python interactive/console.py --db .runs/personal.sqlite --resume "$TICKET" \
  --artifact-dir .runs/personal --keys 0,2,16
```

Omit `--keys` to open an interactive session on that ticket. `step` and `pixel` work independently of model loading. Omit `--grant-word` at creation to permit inspection and keep the arena read-only to model-generated edits.
