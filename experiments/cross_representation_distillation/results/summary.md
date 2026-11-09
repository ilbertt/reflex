# Measured summary

Values are means ± sample standard deviation over three seeds.

| Condition | Inference params | Test action | Test success | OOD action | OOD success | Composition | Paraphrase | Train time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| scratch | 230,658 | 69.99% ± 1.67 | 3.82% ± 1.67 | 60.49% ± 1.11 | 3.39% ± 0.69 | 0.00% ± 0.00 | 8.85% ± 0.90 | 216.7 ± 16.0 s |
| static | 335,394 | 69.07% ± 1.12 | 3.47% ± 0.60 | 59.65% ± 0.92 | 2.95% ± 1.31 | 0.00% ± 0.00 | 8.33% ± 3.25 | 236.0 ± 3.1 s |
| token | 354,210 | 70.72% ± 1.26 | 3.65% ± 0.90 | 60.48% ± 1.82 | 2.78% ± 1.43 | 0.00% ± 0.00 | 7.29% ± 3.25 | 371.3 ± 32.2 s |
| latent | 438,882 | 69.58% ± 1.74 | 3.30% ± 0.30 | 59.71% ± 1.26 | 2.60% ± 0.69 | 0.00% ± 0.00 | 5.21% ± 1.80 | 221.9 ± 3.6 s |
| latent_distill | 438,882 | 69.68% ± 0.91 | 2.95% ± 1.20 | 57.53% ± 1.07 | 1.65% ± 0.84 | 0.00% ± 0.00 | 3.12% ± 1.56 | 267.9 ± 35.1 s |
| static_random | 335,394 | 65.26% ± 2.44 | 2.60% ± 0.90 | 57.29% ± 1.09 | 2.60% ± 0.45 | 0.00% ± 0.00 | 5.21% ± 0.90 | 218.0 ± 14.4 s |
| static_shuffled | 335,394 | 70.14% ± 1.60 | 3.99% ± 1.20 | 60.60% ± 1.15 | 3.30% ± 0.66 | 0.00% ± 0.00 | 6.25% ± 1.56 | 184.1 ± 6.4 s |
| token_shuffled | 354,210 | 70.92% ± 1.33 | 5.38% ± 1.83 | 60.28% ± 1.79 | 3.65% ± 0.78 | 0.00% ± 0.00 | 9.38% ± 4.13 | 279.7 ± 1.8 s |

## OOD success by shift

| Condition | Registers | Values | Longer | Memory | Composition | Paraphrase |
|---|---:|---:|---:|---:|---:|---:|
| scratch | 5.73% ± 3.25 | 0.00% ± 0.00 | 1.04% ± 0.90 | 4.69% ± 0.00 | 0.00% ± 0.00 | 8.85% ± 0.90 |
| static | 4.69% ± 1.56 | 0.52% ± 0.90 | 0.52% ± 0.90 | 3.65% ± 3.93 | 0.00% ± 0.00 | 8.33% ± 3.25 |
| token | 4.69% ± 2.71 | 1.04% ± 0.90 | 0.00% ± 0.00 | 3.65% ± 3.61 | 0.00% ± 0.00 | 7.29% ± 3.25 |
| latent | 4.17% ± 3.25 | 1.04% ± 0.90 | 1.56% ± 1.56 | 3.65% ± 1.80 | 0.00% ± 0.00 | 5.21% ± 1.80 |
| latent_distill | 2.60% ± 1.80 | 1.56% ± 1.56 | 0.52% ± 0.90 | 2.08% ± 2.39 | 0.00% ± 0.00 | 3.12% ± 1.56 |

## Sample efficiency: 256 training scenarios

| Condition | Test success | OOD success |
|---|---:|---:|
| scratch | 0.17% ± 0.30 | 0.43% ± 0.15 |
| static | 0.00% ± 0.00 | 0.43% ± 0.15 |
| latent | 0.52% ± 0.52 | 0.52% ± 0.26 |

## Same 90-task text-to-code cohort

Text-to-code: 3.33% success, 8.89% compile rate, 28.03 s/task, 328.1 generated tokens/task.

| Direct condition | Success on same cohort | Mean closed-loop latency |
|---|---:|---:|
| scratch | 3.70% ± 1.28 | 9.90 ms |
| static | 3.33% ± 2.94 | 10.27 ms |
| token | 2.96% ± 0.64 | 11.98 ms |
| latent | 1.85% ± 1.28 | 13.38 ms |
| latent_distill | 3.70% ± 1.70 | 13.88 ms |
