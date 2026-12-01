# Learned numerical state edits

The edit pilot continues the pretrained native program adapter in a separate checkpoint. A fixed mode prefix describes an aligned four-byte arena word and names A (offset 0), B (4), position (16) and velocity (20). The model receives that prefix and the verbatim request. The model generates the operation, address and value. The driver validates the completed numerical message and supplies the program's existing capability and observed version. The edit path does not interpret the request text.

## Wire format

The edit channel borrows unused numerical IDs 66 and 67 for READ and WRITE. A message contains one command and a COMMIT. It uses existing local RABI symbols for arena handle 801, u32 memory width 112, immediate marker 114, signed ZigZag integers in base 128, and commit 65. The format is `OP REGION MEM32 IMM offset [IMM value] COMMIT`. The grammar applies only after the model finishes an unconstrained generation. The program construction ABI retains its own grammar.

The decoder requires canonical numbers, region 1, an aligned offset in 0–65,532, and for WRITE a signed or unsigned 32-bit value. It packs validated operands directly into the RCTL READ or WRITE payload. Malformed commands, absent commits, stale versions and writes outside the original capability grant are refused. The request starts at the current persisted revision, or the caller can require a specific revision. Concurrent modification during model generation invalidates the operation. Readback records the actual word and committed revision. For writes, an incorrect but decodable model output can change a permitted field to the wrong value. Single-field grants bound this exposure. Evaluation checks field, value, neighboring memory and version on a disposable application.

## Corpus and replay

The corpus has 324 supervised training requests, 18 validation requests and 18 test requests. Each held-out split has 12 writes with unseen offset/value combinations and wording, and six read paraphrases. Each offset and value appears elsewhere in training. Each reference operation was applied to the real SQLite/RCTL service, where sentinel values identify neighboring cells. Multiple phrasings share targets in the training split. These results concern a small word-edit language. The pilot does not train executable-block edits.

```sh
python edit_control.py dataset --out dataset/edits.jsonl
python train.py --backbone "$BACKBONE" --arm native --resume "$NATIVE_PROGRAM_ADAPTER" \
  --corpus dataset/edits.jsonl --steps 100 --batch-size 12 --out .runs/edit-pilot
python edit_control.py evaluate --backbone "$BACKBONE" --adapter .runs/edit-pilot \
  --splits validation test --out results/edit-heldout.jsonl
python -m pytest -q tests/test_edit_control.py
```

For a live single-word edit, create an application using the program adapter and explicitly grant the selected four-byte arena field at creation. Use the edit adapter with the application's actual database, private ticket and optional expected revision. The resulting JSON records the numerical prediction, decoded action, observed values and version. Keep the ticket separate from exported artifacts.

```sh
python edit_control.py apply --db "$DATABASE" --ticket "$TICKET" --backbone "$BACKBONE" \
  --adapter .runs/edit-pilot --expect-version 1 --request 'Set A to 7.' --out results/edit-live.json
```
