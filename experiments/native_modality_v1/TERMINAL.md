# Native application terminal

The terminal passes the user's request to the trained native adapter. Its generation result is a list of numerical RABI IDs. The kernel commits the program when the Rust linker validates the stream. An isolated x86 frame worker then executes it. Running frames and reopening an application require neither the model nor the linker. The terminal does not evaluate whether an arbitrary freeform program satisfies the user's intent.

From `experiments/native_modality_v1`, build the [native bridge](NATIVE_PATH.md) and activate the experiment's Python environment. Set `BACKBONE` to the backbone path used for training and `ADAPTER` to the native adapter checkpoint or its directory.

```bash
python terminal.py --backbone "$BACKBONE" --adapter "$ADAPTER" \
  --db /tmp/reflex-terminal.sqlite --artifact-dir /tmp/reflex-terminal-first \
  --prompt 'Build a live word calculator. Add arena words A and B, keep the low byte, and display the result at pixel (0,0).' \
  --a 7 --b 3 --steps 2 --keys 0,2

python terminal.py --db /tmp/reflex-terminal.sqlite \
  --resume /tmp/reflex-terminal-first/app.ticket \
  --artifact-dir /tmp/reflex-terminal-replay --steps 2 --keys 16,0
```

The example is a live request to the selected checkpoint. The printed pixels report what the generated program did. Issuing the second command resumes at the next frame in the same SQLite database. To replay from frame zero, start a separate installation. The same ticket can also be opened from a new interactive terminal.

A and B initialize the first two little-endian u32 arena words. The remaining 64 KiB arena starts at zero. Key bits represent left (1), right (2), up (4), down (8), and action (16). `--keys` accepts one integer to repeat or a comma-separated sequence of integers. Without `--steps` the terminal runs the sequence once. `--max-tokens` defaults to 256 numerical outputs. A generation stopping at its limit is recorded as incomplete.

## Optional learned state edit

The constructor checkpoint builds programs. A separately trained edit checkpoint can issue one numerical state edit against a selected program. At creation, explicitly grant one aligned u32, for example `--writable-offset 0 --writable-bytes 4` for word A. The default grants zero writable bytes. The field and write width cannot be enlarged on replay.

```bash
python terminal.py --db /tmp/reflex-terminal.sqlite \
  --resume /tmp/reflex-terminal-first/app.ticket --artifact-dir /tmp/reflex-terminal-edit \
  --backbone "$BACKBONE" --edit-adapter "$EDIT_ADAPTER" \
  --edit-request 'Set arena word A to 9.' --expect-version 3 --steps 1 --keys 0
```

This example assumes the application was created with the A grant and remains at revision 3 after its first two frames. Each successful state write and frame increments the revision. The editor records generation IDs, decoded action, readback and kernel status in `edits.jsonl`. A successful kernel write establishes what changed. Compare the readback and subsequent frame against the requested behavior to score the model's edit. An explicit stale revision, a different field or an invalid action prevents the edit. The terminal runs no follow-up frame when the editor rejects a scripted request.

Choose a new or empty artifact directory for each noninteractive attempt. `attempt.json` contains the exact prompt, generated IDs, stop reason, generation timing and installation result. The terminal captures `program.rabi`, `program.bin`, SHA-256 digests and decoder/encoder/linker timings inside the actual installation call. `app.ticket` is a private 24-byte bearer capability written with mode 0600. Keep it with the original database when resuming. `frames.jsonl` records each observed version, frame number, key mask, return status, arena and framebuffer digests, raw XRGB pixel (0,0) and step wall time. The first four frames of each step command are also saved as PNGs. Incomplete generations and kernel faults retain their observed failure.

## Interactive use

```bash
python terminal.py --backbone "$BACKBONE" --adapter "$ADAPTER" \
  --db /tmp/reflex-terminal.sqlite --artifact-dir /tmp/reflex-interactive
```

Type a freeform request to create the first program. With a program selected, enter `step 0,2,16`, `read 0 8`, or `pixel 0 0` to advance frames, inspect arena bytes, or read a pixel. `open /path/to/app.ticket` selects a saved program. `new REQUEST` creates a separate application. `modify REQUEST` invokes the separately supplied `--edit-adapter`; without it, the terminal reports the constructor's untrained edit capability and preserves the program. With an edit adapter and selected program, a freeform line also requests a state edit. Executable-block editing is outside this learned editor. Type `quit` to leave the terminal.
