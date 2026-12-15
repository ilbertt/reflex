# Verified numerical experience

The [generator](GENERATOR.md) compiles a restricted conventional language offline. The [evaluation steward](SEAL.md) separately wrote the 64 target computations and a second wording for each, plus eight live requests and two prerequisites. The sealed references were unavailable to fitting and search. After publication the tasks are no longer blind.

## Growth on Boat

| Accepted programs | Control shapes | Dependency graphs | Coarse dependency graphs | Behavior signatures |
|---:|---:|---:|---:|---:|
| 1,000 | 125 | 995 | 969 | 992 |
| 10,000 | 265 | 9,600 | 8,558 | 9,395 |
| 100,000 | 503 | 90,562 | 70,291 | 84,630 |

These are nested prefixes of a fixed seed-21 stream. A separate two-worker pilot measured the first thousand. Three workers generated the full archive in about 108 seconds. All 100,000 items have distinct texts and exact normalized programs. The filter discarded 15,952 exact duplicates and 72 duplicated wordings. The independent exclusion list removed 1,271 behavior matches, 41 exact matches and 12 dependency matches. Counts use the first rejection reason. See [raw audit](results/growth.json).

The 16 common inputs per program give 1.6 million retained source/VM comparisons. Every comparison includes the entire resulting input array, state, signed result and exact overflow status. Traces on two inputs per item include branch counts, first and last block snapshots, live producer choices, faults and state. The G18 sequence doubles as the construction tape. Reexecution supplies full intermediate traces. A finite fingerprint can merge distinct functions. Both source and request come from a common generator, so the differential tests cannot exclude a shared misunderstanding of intent.

Canonical dependency hashes erase arbitrary names, layouts and constants. The coarse variant additionally groups scalar operations. Under that approximation 29.71% of the final programs repeat a previous structure. Behavior signatures distinguish outputs on a fixed observation bank. Neither a literal change nor a relabeling counts as a newly discovered algorithm. Eleven named families represent construction provenance. The large archive is a measure of data production capacity. It was not all used for gradient updates.

## Fitting subsets

The first 20,000 records supplied 256 development tasks with distinct behavior hashes. The program builder excluded every match to those hashes from both training subsets. Source, labels and target actions for development were kept on Boat. Only development requests and IDs reached the GPU. Candidate rows were grouped by family and 16-row length bucket. Within each group the concentrated condition takes the most frequent shapes first. The dispersed condition cycles through shapes. Each paired cell takes identical counts from every stratum. Training subsets can overlap.

| Cell | Shapes | Average rows | Programs with calls | State writes | Nested loops |
|---|---:|---:|---:|---:|---:|
| Concentrated 1k | 22 | 49.86 | 201 | 511 | 75 |
| Dispersed 1k | 272 | 52.91 | 725 | 481 | 75 |
| Concentrated 4k | 25 | 49.48 | 719 | 2,066 | 270 |
| Dispersed 4k | 312 | 52.10 | 2,405 | 1,890 | 270 |

The 4k cells each have 393 two-pass programs, 270 triangular scans and 567 coupled accumulators. Calling a helper changes control flow even if an inline equivalent exists. More calls and a longer mean program in the dispersed condition limit attribution to diversity alone. [Design details](results/design.json) give opcode and branch frequencies. Exposure is matched by optimizer updates and programs per batch. The different row counts change useful token exposure.

## Independent checks

Across both 4k cells and development, 264,192 checks compared the originals with handle permutation and commutation variants. Unchanged commutations count as checks, never as new tasks. No evaluated request, exact graph or canonical dependency match occurred in these subsets. Shared families and topologies for familiar and compositional tasks are intentional. The steward independently checked disjointness of C control flow and D family labels. The generator held out all final behavior hashes, including for A. [Commitments](results/manifest.json) and [file hashes](results/bank.sha) allow a fresh replay. The compressed archive hash is the original byte digest. Rebuilt gzip streams can have different timestamps. Compare decoded content and stable fingerprints.

The corpus used procedural source and independently authored reference tasks. Representation alignment uses the frozen coding model's hidden states on verified conventional programs. No teacher-generated program was substituted into the training targets. Numerical generation never invokes the source compiler.
