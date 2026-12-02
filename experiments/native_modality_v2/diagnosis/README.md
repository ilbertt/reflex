# Where native v1 lost correctness

The deterministic 100-update comparison included **12 training prompts and 12 validation prompts**. Assembly passed 15/24 and native passed 5/24. Five tasks passed in both arms, ten passed only in assembly, and nine failed in both. All 24 native streams linked. Of the 19 native failures, 14 first diverged at an instruction opcode, two at a register, two at an immediate digit and one at an address displacement. Ten of the failures came from validation, where the corresponding counts were seven, one, two and zero.

At 400 updates the primary assembly adapter passed 37/39 validation tasks. Native passed 27/39. All twelve failed native outputs linked, and each first diverged at an opcode after a median of 27 correct numerical symbols. Eleven produced incorrect behavior and one faulted in the bounded emulator. Opcode-sequence alignment across these failures found 18 omitted operations and 37 extra operations. One failed program repeated adjacent identical commands more often than its reference. None first diverged by emitting COMMIT. An alignment describes differences between implementations. Execution determines correctness.

On the 30 systematic test programs at 400 updates, 24 native streams passed, including two with different numerical sequences from their references. Across all 87 evaluation prompts, applying v1's generic grammar to the same adapter raised the number of linked programs from 59 to 82 and functional successes from 47 to 51. The held-out reaction family illustrates the difference. With the grammar, all 18 native generations chose an immediate instead of a memory operand at symbol index 7. Thirteen linked and none passed. Assembly linked all 18 and passed none. This pattern is consistent with selecting a familiar program skeleton in place of the requested algorithm.

## What one corrected decision changed

For each linked native failure, we found the first numerical mismatch following an exactly matching prefix. We substituted one reference symbol only when it preserved the field role, register width, immediate continuation, available branch definition or opcode operand form as applicable. We checked the resulting grammar and ran the changed executable against the same behavioral checker and tapes. The remainder was the model's original output. We skipped incompatible or ambiguous substitutions, including changing an immediate into a memory expression or replacing a block definition.

| Cohort | Linked native failures | Eligible single edits | Rescued |
|---|---:|---:|---:|
| Deterministic reference, 100 updates | 19 | 11 | 2 |
| Primary validation, 400 updates | 12 | 10 | 1 |
| Primary systematic test, 400 updates | 6 | 3 | 0 |
| Primary held-out family, 400 updates | 13 | 0 | 0 |

Across all 40 archived cohorts there were 1,722 generation records and 238 eligible edits. Twenty-five edited programs passed, including 17 opcode, six immediate, one displacement and one register correction. This pooled count includes repeated deterministic runs and repeated tasks across checkpoints. Each rescue shows that changing that specific field was sufficient for those already-generated instructions and test inputs. A failure to rescue leaves open whether freshly generating a new suffix after a corrected decision could succeed.

## Initialization and learning curves

Of the 807 numerical rows in v1, 85 wire IDs occurred in the original training programs. Six pairs among those 85 had exactly equal starting anchors on both the embedding and output-projection sides. Three pairs represented a 64-bit register and its address-base form. Two pairs represented scale and integer symbols. The digit rows for 13 and 31 also coincided. For both shipped program adapters, the learned rank-16 delta separated every one of these pairs. The median delta norm divided by original anchor norm was 0.657 on the 400-update adapter and 0.930 on the 700-update views adapter.

After 100 ordinary-CUDA updates, semantic initialization passed 9/24 against random initialization's 0/24. Both used the same original program corpus. The last ten mean training losses were 0.074 and 0.245. The original, deterministic and longer trajectories are preserved separately in the machine-readable output. At 400 updates the native mean of the final ten training losses was 0.0104, versus 0.00058 for assembly. Their vocabularies and target lengths differ. By the 700-update plain continuation native validation had reached 36/39 with training loss 0.00148, yet the held-out family still scored 0/18. These observations support testing a curriculum that transfers operation choices alongside diverse program structures. A pointer head would address little of the observed first-error distribution on familiar families.

## Predictions given the correct prefix

We also ran both exported 400-update adapters on every reference prefix for the 39 validation tasks. Native predicted 589/603 opcodes, 589/589 registers, 108/108 branch references and 190/192 immediate digits correctly without a grammar mask. All 610 addressing fields (memory width, base, index, scale and displacement) were correct. The grammar rescued one immediate digit and zero opcode decisions. Across the 39 tasks, the position of the first constrained teacher-forced error matched the archived free generation in every case. The first affected field was an opcode in all 12 imperfect native outputs.

Assembly correctly predicted all 612 subword pieces labeled as operations, all 1,051 register pieces and all 81 branch-reference pieces. Its two raw prediction errors involved one number and one width piece, each on a different program. Operation-token prediction on an exact prefix is therefore a discriminating measurement for a progressive curriculum on this validation set. The test should also include executions on a different corpus and seed. [Native teacher-forced records](teacher-results/native.jsonl) · [Assembly teacher-forced records](teacher-results/assembly.jsonl)

## Reproduction

From the repository root, build the release Rust bridge and the v0 ABI encoder using their Cargo manifests. With the v1 Python dependencies installed, run the archived generation diagnosis in tmux.

```bash
python experiments/native_modality_v2/diagnosis/analyze.py --out /tmp/reflex-v1-diagnosis
python -m pytest -q experiments/native_modality_v2/diagnosis/test_diagnosis.py
python experiments/native_modality_v2/diagnosis/teacher_forced.py \
  --backbone /tmp/reflex-v1/qwen --out /tmp/reflex-teacher
```

The first command reads all v1 program cohorts used in the original replay, all training traces and the two exported numerical program adapters. Each per-attempt row identifies its original full output by cohort name and task ID. Assembly output is converted offline for canonical field comparisons where possible. Original execution scores are preserved even when the offline conversion fails. The script writes per-attempt records and cohort/split summaries. [All attempts](results/v1-attempts.jsonl) · [Cohorts, split results, training traces and anchor measurements](results/v1-summary.json)

The last command performs a separate neural evaluation on the 39 v1 validation tasks with both 400-update adapters. It operates on every gold prefix. It saves raw top-1 predictions, per-position negative log likelihood, the first mismatched field and aggregate correct/total counts by field. It also computes native top-1 after the task-independent grammar mask, excluding the model-only EOS after COMMIT. Assembly uses character offsets from the original tokenizer and reports mixed-role pieces separately. BPE pieces and numerical wire fields have different denominators. Functional execution is the primary comparison.

## What the frozen v2 models emitted for unfamiliar families

After selection and final evaluation, we compared the three 1,000-update native models' greedy outputs on the same six key-history and eight ring-recorder tasks. Every model passed 0/14. All 18 key-history outputs linked. Every one first diverged at symbol index 12, where the reference masks the saved history using AND. Eleven emitted MOV and seven emitted a logical right shift. On the ring recorder, the first divergence concerned the destination register at index 6 in ten outputs and the memory operand at index 7 in fourteen. A different register assignment can implement the same algorithm. These first differences describe where a sequence departed from the reference; the behavioral tests establish the failure.

| Model | Key-history linked / tasks | Ring-recorder linked / tasks | Linked programs with incorrect observations | Linked programs with runtime failure |
|---|---:|---:|---:|---:|
| Direct, seed 42 | 6/6 | 7/8 | 13 | 0 |
| Direct, seed 91 | 6/6 | 8/8 | 7 | 7 |
| Progressive, seed 42 | 6/6 | 8/8 | 9 | 5 |

Across 42 attempts on 14 tasks, none emitted an opcode sequence identical to one of the 100 distinct sequences among the 445 training programs. No linked image exactly matched a training executable. None emitted its reference's full opcode sequence either. The observed failures therefore include novel combinations of familiar operations. The models could link most such combinations, but none implemented the requested behavior on the scoring tapes. Replay the analysis with `python experiments/native_modality_v2/diagnosis/v2_family.py --check`. [Per-attempt evidence](results/v2-family.json)
