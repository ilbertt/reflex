# Reflex v3 study

**Progressive native generation passed 5, 4 and 4 of 28 fresh requests across three seeds. Matched assembly passed 4, 4 and 2. Direct native passed 2, 3 and 4.** Progressive exceeded assembly in two seeds and tied in the third, meeting the narrow preregistered overall seed-count rule. Direct exceeded assembly in one seed. Every primary model scored zero on the unfamiliar families, new mechanism composition, long scan and paraphrases. The progressive transfer criterion was unmet.

| Model, 1,000 updates | Seed 42 | Seed 91 | Seed 137 | Median /28 |
|---|---:|---:|---:|---:|
| Direct native | 2 | 3 | 4 | 3 |
| Progressive native | 5 | 4 | 4 | 4 |
| Matched assembly | 4 | 4 | 2 | 4 |

The gains came from the six familiar-family requests and four new workbench variants. On those cohorts, direct scored 1/6 and 1/4 at seed 42, 3/6 and 0/4 at seed 91, then 3/6 and 1/4 at seed 137. Progressive scored 3/6 at every seed, with 2/4, 1/4 and 1/4 on the workbench. Assembly scored 3/6, 3/6 and 2/6, and 1/4, 1/4 and 0/4 respectively. Each model saw the same 3 composition, 8 unfamiliar-family, 4 long and 3 paraphrase requests. All 32 positive primary attempts passed three additional independent hidden input seeds. These were 10 distinct task/image pairs. [Paired per-task results](results/metrics.json) · [Representative failures and additional execution tapes](results/generalization-audit.json)

![Paired model outcomes across three training seeds and six test cohorts](results/primary-comparison.png)

## Compute and latency

The seed-42 comparison used 2,217,367 trainable native parameters and 2,179,072 for assembly. A complete run with batch size four presented 4,000 program examples. The table counts supervised response positions and synchronized optimization time. Data preparation, evaluation, checkpoint I/O and deployment are additional wall time.

| Seed 42 | Response targets | Optimization seconds | Targets/s | Peak allocated GiB | Validation at ~65k targets |
|---|---:|---:|---:|---:|---:|
| Direct | 251,247 | 256.60 | 979 | 8.31 | 2/20 at update 259 |
| Progressive | 259,540 | 257.25 | 1,009 | 9.52 | 2/20 at update 224 |
| Assembly | 381,715 | 301.90 | 1,264 | 9.64 | 4/20 at update 169 |

On the 28 seed-42 final requests, mean active neural steps were 62.25 direct, 60.68 progressive and 109.29 assembly. The shared batched panels executed 324, 254 and 618 transformer calls, including padding until the last active response in each batch. On six preselected singleton requests, median warm prompt-to-executable time was 0.971 s, 1.002 s and 1.773 s. Direct and progressive linked all six; assembly linked five. Median construction took 0.093 ms, 0.096 ms and 5.199 ms respectively. The three models passed 0, 1 and 0 of these six functional checks. Shorter time to a linked image on this small panel is distinct from time to a correct application. Execution/verification time and live per-frame worker time are available separately in the records. [Singleton timing measurements](results/latency/)

## Historical progressive-migration replication

With the original v2 training corpus and 1,000 progressive updates, the independent seeds 91 and 137 passed **16/19 and 18/19** familiar-family tests. The original seed 42 passed 18/19, giving 52 successes in 57 repeated task evaluations. All three scored **0/14** on the two unfamiliar v2 families. The stronger familiar-family result replicated on this fixed panel. It did not extend to an unfamiliar application family. Seed 42 ran on the earlier A40 and the two new fits ran on an A5000. [Historical attempts and summary](results/historical/) · [Preregistration](PREREGISTRATION.md)

## Exact user-supplied values

The typed interface enumerates every explicit integer literal in a request, preserves its mathematical value, exposes the mentioned catalog fields, and assigns request-scoped handles. A 44,532-parameter bidirectional recurrent selector sees the surrounding words and generic integer/field markers. For each candidate integer it predicts skip or an operation and field mention. The resulting integer IDs encode SET, ADD, SUB or decline, a destination, and the selected value occurrence. Magnitudes are carried by typed objects. A pinned application capability and revision, a one-use request scope, type/range checks, and one atomic kernel write protect the transaction. The code never chooses a target by matching a requested value against a reference label. [Protocol and input contract](binding/PROTOCOL.md)

The selector completed **132/132 unambiguous exact edits** on the prespecified primary endpoint, compared with **7/132** from the inherited Qwen direct-numerical editor. Destination accuracy was 132/132 and 107/132 respectively. Across the 228 requests, the selector completed all 228, including 24 ambiguity declines, 24 arithmetic edits and 24 multi-field edits. Both controllers' 456 action streams replayed against the real persistent kernel. The fixed optimizer run took 8.56 s on the A5000, peaked at 39,416,832 allocated CUDA bytes and selected step 100 using 128 validation cases. [Full per-cohort scores](results/binding/metrics.json) · [Training and validation trace](results/binding/training.json)

This comparison changes both the representation and the controller. The inherited editor can write one immediate word; the typed runtime adds explicit references, arithmetic operations and atomic multi-field transactions. The primary endpoint measures exact values on the fixed request distribution. It does not by itself establish robust interpretation of arbitrary language. The separate handwritten panel was frozen before its outputs were examined.

## Primary design and independence of splits

The primary training pool has 632 requests, with a 445-program v2 training base, 142 new computation examples, and 45 workbench examples. Each treatment uses the same prompts, targets, seed-conditioned sampler and 1,000-update budget. The direct and progressive arms use the v2 native head and LoRA settings. Assembly projects onto the original Qwen language vocabulary. Validation comprises 20 requests and final testing comprises 28. Program variants and their paraphrases remain in a single split. Three paraphrase test prompts share images with the familiar test cohort. The algorithm panel's 24 requests represent 21 images and six independent laws; the four workbench tests introduce three more law groups. Per-template and per-image outcomes qualify the per-request rates. [Corpus audit](corpus/README.md) · [Frozen row identities](results/corpus-manifest.json)

The fixed response allowance is 384 IDs across arms. The longest numerical and assembly references need 149 and 248 positions respectively. Score one greedy generation per test request. Functional success requires completion, linking and agreement with an independent full-frame and arena oracle. Model generation receives only the natural-language request. The numerical path disables output text decoding and assembly conversion, and counts actual transformer calls. All execution timings here are for a bounded emulated environment. [Verifier and scoring path](study.py)

Every primary copy request in the typed study uses a masked word sequence that occurs in training. Masking erases the literal and the field name. The model still selects among candidate value and field occurrences, but the result measures exact new values in familiar request structures. Across the procedural test, 204/228 masked sequences occur in training. The 24 held-out paraphrases have new masked sequences. The primary metric requires the complete resulting state and revision to match. An isolated handle-set score alone can miss swaps between two selected fields.

The long-program test asks for fresh conditional scanning and painting laws. Its references are 84–88 native IDs, above the training median of 56 and within the training maximum of 138. It tests a more involved law, not length extrapolation. The novel-composition cohort comprises three variants of one indexed-bank update, and the eight unfamiliar requests cover two families. These small group counts limit population-level conclusions about general-purpose programming.
