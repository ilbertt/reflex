# Verified application corpus

`verified.jsonl` contains 360 locally authored procedural applications for the Zero-App 160×120 frame ABI. Each line pairs one prompt with assembly, numeric RABI symbols, the linked machine image and a functional oracle. Programs use seven families and 120 authored algorithm templates. Examples in one family share primitives, control flow and prompt wording. The corpus measures generalization within this workload.

| Family | Programs | Behavior |
|---|---:|---|
| Word calculator | 90 | Combine two inputs and transform the result into a live 32-bit pixel |
| Sample reducer | 75 | Filter an input array, then count, sum, XOR, minimize or maximize accepted words |
| Event counter | 60 | Apply a counter or bit update on a held, idle, pressing or releasing key |
| Mathematical tile | 54 | Render a 16×8 coordinate formula through a palette with a live phase |
| Rail simulation | 36 | Integrate signed velocity with control, gravity, drag or a spring and three boundary rules |
| Catch game | 27 | Move a player, draw a target and award points under distinct input and score rules |
| Reaction game | 18 | Respond to a timed signal, update a persistent score on hits or misses, and display the result |

## Split construction and duplication

The generator groups every variant of an authored algorithm template. It also normalizes numeric constants in assembly and joins groups with identical instruction shapes. The resulting 109 connected groups are indivisible. The entire reaction-game family is held out. The remaining groups are deterministically shuffled by SHA-256 inside each family before assignment. Train has 273 records, validation 39, systematic test 30 and held-out family 18. The train and systematic test sets intentionally share operations and task families.

All 360 machine-image hashes, prompts and IDs are unique. As a second audit, independent Python oracles process the same 16 scenarios of 16 frames each. The 360 observed framebuffer/arena signatures are distinct. These finite probes detect behavior aliases in sampled inputs and leave formal equivalence open. `audit.json` records split counts, group counts, discarded programs, alias groups and blank-program controls.

## Execution and scoring

The generator submits each assembly listing to the pinned upstream micro-assembler in an x86 emulator. It separately converts the listing to local numeric RABI IDs and runs the Rust encoder. It executes each resulting image on two hidden eight-frame tapes. Each frame has a 64 KiB arena, a 100,000-instruction budget and a 150 ms emulator deadline. All 11,520 verification frames passed. These are emulated x86-64 results.

The oracle computes expected output from the task semantics in Python. It checks presentation status, every framebuffer byte, and the first 96 arena bytes after each frame. The candidate may use the rest of the arena as scratch. Time, keys, initial words, array values and persisted state exercise the application across frames. Every row rejects an executable that immediately presents a blank frame. The initial checker admitted that executable on seven reductions whose sampled outputs happened to be zero. The final arrays include discriminating parity and nonzero-minimum cases.

For model scoring use `corpus.verify(row, candidate_machine_bytes, hidden=True)`. The return contains `functional_pass`, executed frame count and an error for failures. Set `hidden=False` for formative inputs, or pass an integer `seed` for a fresh randomized replay. Tapes are deterministic for reproducibility. The models receive the natural-language prompt only. The oracle, IDs, hidden observations and references belong to the evaluator.

## Fields

| Field | Contents |
|---|---|
| `id`, `family`, `template`, `template_group`, `split` | Stable identity and grouping used to assign splits |
| `prompt` | Natural-language task and common ABI / observable-output contract |
| `assembly`, `source_sha256` | Original assembly and SHA-256 of its UTF-8 bytes |
| `native` | Local RABI vocabulary IDs in emission order, including block construction and commit |
| `code_hex`, `code_sha256` | RABI machine image and SHA-256 of the binary bytes |
| `upstream_code_hex` | Machine image returned by the independent upstream assembler |
| `oracle`, `verification` | Python oracle parameters and the observed original/ABI success and frame counts |
| `provenance` | Corpus generator attribution |

Rebuild from the v1 experiment with the v0 release encoder built and Unicorn 2.1.4 available. The process pool is used only for offline corpus generation.

```sh
python corpus.py --workers 4
python -m pytest -q tests/test_corpus.py
```

## Execution-grounded replay

Collect native attempts on the original training prompts with `evaluate.py --splits train --training-tapes`. Use multiple draws to measure repeated failures. The feedback builder checks the logged ID, family and complete prompt against the training cohort before it links any candidate. The original validation, test and held-out task IDs cannot enter replay.

```sh
python feedback.py --attempts results/train-first.jsonl results/train-second.jsonl \
  --out results/train-replay.jsonl --max-positives 48 --max-corrections 24 --min-failures 2
```

Each admitted sampled trajectory must have reached COMMIT, passed the original evaluation, linked through the numeric API and passed two local execution checks. The checks use eight public frames and sixteen additional frames on a fresh deterministic seed for that training task. Distinct emitted symbols count as an alternative even when a different instruction sequence computes the same output. `--alternatives-only` selects those alternatives. An alternative row carries an empty assembly field, and all replay rows target the native arm.

A correction is the independently relinked and reverified original corpus target for a training prompt with the requested minimum number of failed attempts and no reconfirmed sampled success. Corrections can reweight difficult examples. They do not measure newly discovered solutions. Exact duplicate log entries never count as independent evidence. By default, repeated verified targets for the same prompt are also deduplicated. Options cap each prompt, total sampled rows and total gold corrections. The adjacent summary records which rows came from sampled alternatives, sampled references or reference corrections.

Feed the replay JSONL to `train.py --arm native --replay results/train-replay.jsonl`. A run with zero admitted rows provides no execution-grounded training signal. The generator and tests never seed replay with synthetic positive attempts.

## Training-only expansion

`expansion.jsonl` adds 80 distinct verified programs spanning 78 existing training templates. It varies operand sources, reduction lengths, event masks, rail dynamics, mathematical tile phase and game target positions. Its authored wording describes the same frame ABI. The original 360 rows, original split membership and six challenge inputs stay frozen for this comparison.

The generator checks the original corpus and the six challenge programs for matching prompts, canonical semantic specifications and executable hashes, then excludes normalized instruction shapes belonging to reserved splits or challenges. For commutative calculator operations it sorts source operands when comparing semantic specifications. A separate Python oracle computes a behavioral fingerprint for each candidate over the same 20 scenarios of 19 frames. The original and ABI machine images each execute the corpus's two eight-frame verification tapes.

Each added fingerprint differs from all original and challenge fingerprints. The audit also lists matches among the pre-existing frozen inputs. The handwritten `clock_bits` request is semantically equivalent to the original training task `word_calculator.xor.bits.tickB` by commutativity of XOR. Two pairs of original minimum reductions coincide on this particular fingerprint set and separate on the original corpus' different probes.

```sh
python expand.py build
python expand.py combine --out .runs/expanded.jsonl
python -m pytest -q tests/test_expansion.py
```

The combined training manifest contains 440 rows, with 353 train, 39 validation, 30 systematic test and 18 held-out family. Its first 360 rows are the exact bytes of `verified.jsonl`. Use the combined manifest for the additional matched updates in each arm. `expansion_audit.json` includes the checksums, family counts and excluded candidate counts.

## Alternative descriptions

`python paraphrase.py` renders one further natural-language request from the semantic specification of each of the 353 training images. The renderer takes no previous request text as input. A separate exclusion check compares normalized strings against original, expansion and challenge requests. The six family renderers cover calculators, data reductions, key events, graphics, particle motion and games.

`dataset/paraphrases.jsonl` contains the 353 descriptions and their source IDs and image hashes. The script joins these with their original numerical and assembly targets to produce `.runs/paraphrase-train.jsonl`. Both continuation arms can consume `.runs/paraphrased.jsonl`, which contains 706 training descriptions of the same 353 training images and the 87 frozen evaluation rows. The added descriptions introduce zero new programs. Run `python -m pytest -q tests/test_paraphrase.py` to check the joins, target identity, prompt exclusion and evaluation rows.
