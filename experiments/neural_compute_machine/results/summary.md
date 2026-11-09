# Measured summary

Values are mean ± sample standard deviation over three seeds.

## Full-data comparison

| Controller | Params | Test action | Test success | OOD action | OOD success | Held-out compositions | Train s/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| ncm_attention | 230,658 | 72.44% ± 0.22 | 5.03% ± 0.30 | 57.88% ± 2.16 | 3.96% ± 0.36 | 0.00% ± 0.00 | 326.2 / 258 µs |
| ncm_categorical | 190,386 | 60.83% ± 0.63 | 1.74% ± 0.30 | 53.61% ± 1.03 | 0.62% ± 0.31 | 0.00% ± 0.00 | 221.8 / 209 µs |
| rv32 | 197,985 | 61.42% ± 1.62 | 2.95% ± 0.60 | 54.86% ± 1.30 | 0.94% ± 0.31 | 0.00% ± 0.00 | 232.2 / 219 µs |

## OOD success by shift (full data)

| Controller | Registers | Values | Longer | Memory | Compositions |
|---|---:|---:|---:|---:|---:|
| ncm_attention | 10.94% ± 1.56 | 0.52% ± 0.90 | 1.04% ± 1.80 | 7.29% ± 3.61 | 0.00% ± 0.00 |
| ncm_categorical | 1.56% ± 0.00 | 0.00% ± 0.00 | 0.00% ± 0.00 | 1.56% ± 1.56 | 0.00% ± 0.00 |
| rv32 | 2.08% ± 0.90 | 0.52% ± 0.90 | 0.52% ± 0.90 | 1.56% ± 1.56 | 0.00% ± 0.00 |

## Sample efficiency (OOD execution success)

| Training scenarios | NCM attention | NCM categorical | RV32I |
|---:|---:|---:|---:|
| 64 | 0.00% ± 0.00 | 0.00% ± 0.00 | 0.00% ± 0.00 |
| 256 | 0.94% ± 0.31 | 0.42% ± 0.36 | 0.42% ± 0.18 |
| 1024 | 3.96% ± 0.36 | 0.62% ± 0.31 | 0.94% ± 0.31 |
