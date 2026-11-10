# Generated Experiment 6B measurements

All values below are read from recorded JSON; sample standard deviations are over seeds.

## Closed-loop oracle diagnosis

| Conditioning | Split | Intervention | Reference action | Execution success |
|---|---|---|---:|---:|
| scratch | test | unmodified | 69.99% ± 1.67 | 3.82% ± 1.67 |
| scratch | test | operation | 70.98% ± 1.39 | 4.17% ± 1.88 |
| scratch | test | src1 | 76.00% ± 0.97 | 5.21% ± 1.38 |
| scratch | test | src2 | 75.13% ± 1.45 | 4.34% ± 1.83 |
| scratch | test | sources | 82.24% ± 0.94 | 8.16% ± 0.80 |
| scratch | test | destination | 75.55% ± 1.56 | 8.33% ± 3.65 |
| scratch | test | immediate | 70.30% ± 1.65 | 6.94% ± 0.80 |
| scratch | test | control | 73.49% ± 1.12 | 4.34% ± 1.67 |
| scratch | test | operands | 96.59% ± 0.87 | 49.83% ± 10.16 |
| scratch | test | all_fields | 100.00% ± 0.00 | 100.00% ± 0.00 |
| scratch | ood | unmodified | 60.49% ± 1.11 | 3.39% ± 0.69 |
| scratch | ood | operation | 62.13% ± 0.66 | 4.17% ± 0.45 |
| scratch | ood | src1 | 66.58% ± 0.65 | 5.30% ± 1.05 |
| scratch | ood | src2 | 65.66% ± 0.92 | 3.73% ± 0.84 |
| scratch | ood | sources | 73.01% ± 0.58 | 7.03% ± 1.45 |
| scratch | ood | destination | 65.83% ± 1.28 | 7.81% ± 2.23 |
| scratch | ood | immediate | 60.74% ± 1.09 | 6.94% ± 0.99 |
| scratch | ood | control | 67.10% ± 0.67 | 4.17% ± 0.45 |
| scratch | ood | operands | 89.75% ± 0.99 | 48.00% ± 5.62 |
| scratch | ood | all_fields | 100.00% ± 0.00 | 100.00% ± 0.00 |
| token | test | unmodified | 70.72% ± 1.26 | 3.65% ± 0.90 |
| token | test | operation | 71.24% ± 0.89 | 3.99% ± 1.31 |
| token | test | src1 | 76.44% ± 1.28 | 5.38% ± 0.60 |
| token | test | src2 | 76.27% ± 1.48 | 4.17% ± 1.04 |
| token | test | sources | 83.17% ± 1.25 | 8.68% ± 0.60 |
| token | test | destination | 76.56% ± 1.27 | 7.99% ± 1.83 |
| token | test | immediate | 71.02% ± 1.29 | 6.77% ± 1.38 |
| token | test | control | 73.74% ± 0.26 | 4.17% ± 1.38 |
| token | test | operands | 97.84% ± 1.47 | 64.93% ± 24.15 |
| token | test | all_fields | 100.00% ± 0.00 | 100.00% ± 0.00 |
| token | ood | unmodified | 60.48% ± 1.82 | 2.78% ± 1.43 |
| token | ood | operation | 61.64% ± 1.19 | 3.12% ± 1.19 |
| token | ood | src1 | 66.27% ± 1.84 | 3.99% ± 1.53 |
| token | ood | src2 | 65.73% ± 1.84 | 2.86% ± 1.38 |
| token | ood | sources | 72.50% ± 1.67 | 5.47% ± 1.45 |
| token | ood | destination | 66.00% ± 2.38 | 8.68% ± 3.55 |
| token | ood | immediate | 60.75% ± 1.80 | 6.08% ± 1.73 |
| token | ood | control | 67.01% ± 0.68 | 3.12% ± 1.19 |
| token | ood | operands | 90.77% ± 2.89 | 60.07% ± 17.37 |
| token | ood | all_fields | 100.00% ± 0.00 | 100.00% ± 0.00 |

## Learned controllers

| Controller | Seeds | Test action | Test success | OOD success | Composition | Critical | Permuted test |
|---|---:|---:|---:|---:|---:|---:|---:|
| df_categorical_n256 | 1 | 37.71% ± 0.00 | 1.04% ± 0.00 | 0.26% ± 0.00 | 0.00% ± 0.00 | 0.00% ± 0.00 | 1.04% ± 0.00 |
| df_categorical | 3 | 73.07% ± 0.30 | 2.26% ± 0.60 | 1.82% ± 0.45 | 0.00% ± 0.00 | 0.00% ± 0.00 | 2.26% ± 0.60 |
| df_pointer_bitwise | 1 | 90.55% ± 0.00 | 15.10% ± 0.00 | 13.28% ± 0.00 | 0.00% ± 0.00 | 0.00% ± 0.00 | 15.10% ± 0.00 |
| df_pointer_chunk | 1 | 88.12% ± 0.00 | 18.23% ± 0.00 | 13.28% ± 0.00 | 0.00% ± 0.00 | 0.00% ± 0.00 | 18.23% ± 0.00 |
| df_pointer_feedforward | 1 | 83.87% ± 0.00 | 4.17% ± 0.00 | 5.99% ± 0.00 | 0.00% ± 0.00 | 0.00% ± 0.00 | 4.17% ± 0.00 |
| df_pointer_legacy | 1 | 90.64% ± 0.00 | 15.10% ± 0.00 | 17.45% ± 0.00 | 0.00% ± 0.00 | 0.00% ± 0.00 | 15.10% ± 0.00 |
| df_pointer_n256 | 1 | 70.35% ± 0.00 | 2.08% ± 0.00 | 0.52% ± 0.00 | 0.00% ± 0.00 | 0.00% ± 0.00 | 2.08% ± 0.00 |
| df_pointer_n64 | 1 | 6.04% ± 0.00 | 0.00% ± 0.00 | 0.00% ± 0.00 | 0.00% ± 0.00 | 0.00% ± 0.00 | 0.00% ± 0.00 |
| df_pointer_no_provenance | 1 | 18.77% ± 0.00 | 8.85% ± 0.00 | 5.47% ± 0.00 | 0.00% ± 0.00 | 0.00% ± 0.00 | 8.85% ± 0.00 |
| df_pointer | 3 | 89.19% ± 1.08 | 14.76% ± 3.84 | 11.55% ± 3.28 | 0.00% ± 0.00 | 0.00% ± 0.00 | 14.76% ± 3.84 |

## Paired differences versus same-seed scratch

| Comparison | Difference | 95% scenario-cluster interval |
|---|---:|---:|
| df_pointer_minus_scratch_test | 10.94 pp | [7.12, 15.10] pp |
| df_pointer_minus_scratch_ood | 8.16 pp | [5.56, 10.76] pp |
| df_categorical_minus_scratch_test | -1.56 pp | [-3.99, 0.87] pp |
| df_categorical_minus_scratch_ood | -1.56 pp | [-3.12, 0.00] pp |

## Actual VM-handle relabeling

| Controller | Seed | Test success | OOD success |
|---|---:|---:|---:|
| df_pointer | 0 | 17.71% | 14.58% |
| df_pointer | 1 | 10.42% | 8.07% |
| df_pointer | 2 | 16.15% | 11.98% |
| df_categorical | 0 | 0.00% | 0.26% |
| df_categorical | 1 | 0.52% | 1.04% |
| df_categorical | 2 | 0.52% | 1.04% |

## Chunk decoding

| Condition | Success | Chunk validity | Action validity | Mean rollout ms |
|---|---:|---:|---:|---:|
| chunk1_commit1 | 18.23% | 99.65% | 99.65% | 30.133 |
| chunk2_commit2 | 5.73% | 97.48% | 97.80% | 24.403 |
| chunk2_commit1 | 18.23% | 99.62% | 99.62% | 57.086 |
| chunk4_commit4 | 2.08% | 92.48% | 96.02% | 19.280 |
| chunk4_commit1 | 18.23% | 99.29% | 99.50% | 77.739 |
| chunk4_commit2 | 5.73% | 96.49% | 97.69% | 36.905 |
| chunk8_commit8 | 2.08% | 87.28% | 94.56% | 17.227 |
| chunk8_commit1 | 18.23% | 99.13% | 99.42% | 90.767 |
| chunk8_commit2 | 5.73% | 96.26% | 97.91% | 44.182 |
