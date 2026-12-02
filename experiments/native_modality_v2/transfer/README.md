# Training-only composition practice

The 400-update native v1 adapter's first free-generation error was an opcode on each failed validation task. This train-only intervention gives the model additional practice composing operations with visible consequences. Four schemas generate 24 programs each.

| Schema | Observable behavior |
|---|---|
| Two-channel inspection | Combine A and B, show that intermediate value and its unary transform. |
| Conditional selection | Compare A with B under the requested signedness and show both the flag and selected value. |
| Gated accumulation | Apply a unary transform to a sample and fold it into a persistent word while Action is held. |
| Change-triggered sampling | Compare the current sample to the previous one, conditionally fold B into an accumulator and remember the new sample. |

The practice designs were frozen before the overlap audit. The 96 programs produce distinct linked machine images, distinct complete opcode sequences, and distinct sampled behavior signatures. Each exposes all state and framebuffer updates in its prompt. The frame checker independently computes the expected behavior with Python integer operations. It checks every arena byte, every framebuffer byte and return status for 13 consecutive frames initialized with nonzero randomized data. Both encoder paths passed the same 1,248 frames, and every example rejected an immediately returning blank program. The original short tape left two groups of accumulating programs with identical sampled signatures after hitting saturation. Four asymmetric input pairs at the start of the final tape separated those groups. These finite checks leave formal equivalence open. [Verification audit](audit.json)

The overlap checker consumes each frozen row's machine-image digest, numerical program and split. It measures exact image overlap, exact instruction-and-operand-type overlap after normalizing operands and collapsing variable-length integers, and exact opcode-sequence overlap after dropping operands, blocks and COMMIT. It found zero matches between the 96 practice rows and all 497 v2 corpus rows, including train. It also checked the original v1 corpus, expansion, challenges and blind panel. [Aggregate overlap results](overlap.json)

Append these rows to the common corpus for an augmentation arm. The original v2 validation, test and held-out examples keep their assignments. Each practice schema is a single train-only template group. The adapter receives the prompt and the corresponding native or assembly target through the established training entry point. The generator and behavioral oracle run offline. [Frozen practice examples](practice.jsonl)

From the repository root with the v1 dependencies, Rust bridge and original guest assembler available, run the following in a monitored tmux session.

```bash
python experiments/native_modality_v2/transfer/practice.py --out /tmp/reflex-transfer-check
python experiments/native_modality_v2/transfer/audit_overlap.py \
  --practice /tmp/reflex-transfer-check/practice.jsonl \
  --against experiments/native_modality_v1/dataset/{verified,expansion,challenge,blind}.jsonl \
    experiments/native_modality_v2/data/verified.jsonl \
  --out /tmp/reflex-transfer-check/overlap.json
python -m pytest -q experiments/native_modality_v2/transfer/test_practice.py
```
