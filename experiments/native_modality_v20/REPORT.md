# Structural discovery on a bounded numerical machine

**Execution feedback helped. Learned guidance did not beat search on the primary cohort.** The selected system solved 20 of 48 tasks, including 7 of 12 unfamiliar B tasks. A deterministic prior with identical feedback solved 15 overall and 8 on B. Four incorrect neural selections passed all six public examples. The guest improved to three correct requests but failed the product gate.

[Preregistration](ARCHITECTURE.md) · [Results](results/metrics.json) · [Witness commitments](results/manifest.json) · [Evidence](https://github.com/ilbertt/reflex/releases/tag/native-modality-v20-evidence) · [Replay](README.md)

## What was measured

The protected v19 replay at 5d272dc restored matching boot media, scores including 747/963 aligned producer bindings, graph persistence and the original failures. V19's unfamiliar 0/16 is historical context. All comparisons below use fresh requests. The [steward](SEAL.md) checked 64 trajectories covering 48 final requests, eight calibration requests, six guest requests and two live setups. All were representable and constructively reachable. The 6,504 cases include 471 overflow cases. Original, relabeled and alternate induction programs agreed. The maximum witness cost was 2,129 steps. The small exhaustive domain has 39 input-state pairs per task. No unbounded equivalence proof is claimed.

The [region mechanism](REGIONS.md) sequences one loop, optional early exit, nested guard, scalar expression, update, second carried value, postprocessing branch or call, and state effect. The indexed traversal and these choices impose a strong human prior. The learned head attends to frozen request features separately for eight numerical fields. Its logits score 21,600 assignments. The host and C guest emitters agreed throughout this space, at most 94 graph rows. This establishes finite reachability. It leaves arbitrary loop nests, general topology synthesis and unrestricted applications open. Twelve held-out branch and call shapes for the 40 B through E tasks were disjoint from the 19 shapes in training plus development.

The separate [search implementation](SEARCH.md) uses exact checked execution. Public inputs, observed outputs, state, branch histograms, intermediate registers, faults, mismatches and fuel are recorded. The fixed feedback policy groups candidates by distance from the best observed partial match. It directly uses the number of examples passed. The neural ranker itself has a static request score. The replacement head additionally sees previous choices, numerical discrepancies, branch counts and costs. The main improvement therefore cannot be attributed to an end-to-end learned search policy.

## Selection and coverage

Each cell shows exact selected successes. A is familiar, B intended attainable, C recombination, D frontier and E correction. The last column counts tasks with any correct candidate in budget, even after a wrong selected survivor.

| Method | A /8 | B /12 | C /12 | D /8 | E /8 | All /48 | Any |
|---|---:|---:|---:|---:|---:|---:|---:|
| Static simplicity | 4 | 5 | 0 | 0 | 0 | 9 | 9 |
| Random order | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Simplicity + feedback | 4 | 8 | 2 | 0 | 1 | 15 | 15 |
| Learned order | 2 | 4 | 3 | 1 | 1 | 11 | 11 |
| Learned order + feedback, primary | 5 | 7 | 4 | 1 | 3 | 20 | 23 |
| Dynamic model-free | 2 | 7 | 0 | 0 | 1 | 10 | 10 |
| Dynamic guided | 4 | 6 | 3 | 2 | 1 | 16 | 17 |
| Region memory retrieval | 2 | 0 | 0 | 0 | 0 | 2 | 2 |
| Deterministic field recombination | 1 | 0 | 0 | 0 | 0 | 1 | 1 |
| Frozen v19 pointer / combined, each | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Stock 0.5B text | 1 | 0 | 0 | 0 | 0 | 1 | 1 |
| Adapted 0.5B text | 2 | 0 | 0 | 0 | 0 | 2 | 2 |
| Stock 7B Coder text | 8 | 9 | 2 | 0 | 4 | 23 | 23 |
| Stock 14B Coder text | 7 | 9 | 4 | 1 | 5 | 26 | 26 |

V19 train-graph retrieval and deterministic edits each solved two A tasks. Its function composer solved none. The primary method exceeded these controls on B by 58.3 points, passing the first threshold within the new bounded domain. It lost 8.3 points against the matched feedback baseline (three paired wins, four losses, 95% bootstrap −50.0 to +33.3 points, exact two-sided p=1). Mean capped first-correct cost on B was 47.42 vs 39.67 attempts. Neither the ten-point target nor the alternative cost target passed. Across all cohorts the difference was +10.4 points (10 wins, five losses, −4.2 to +25.0, p=0.302). Related tasks and shared structures limit statistical independence.

The selected model produced **five distinct new control-flow shapes** among 15 correct B through E outputs. The shape count passes the four-shape threshold. We excluded canonical matches against both training cells, development and v19 training memory. This audit covers those executable banks, without making a claim about all past software. Feedback-only search found four new shapes and dynamic model-free search found six. Novelty does not establish neural authorship.

| Attempt limit | 1 | 4 | 16 | 32 | 64 |
|---|---:|---:|---:|---:|---:|
| Feedback only | 1 | 1 | 4 | 10 | 15 |
| Learned only | 0 | 0 | 2 | 7 | 11 |
| Learned + feedback | 0 | 0 | 8 | 11 | 20 |
| Learned + feedback, any correct | 0 | 0 | 8 | 12 | 23 |

One complete expansion costs one candidate and six public calls, so the three equal-budget curves coincide at 6, 24, 96, 192 and 384 calls. Static ranking has no partial-neighbor expansion. Dynamic guided and unguided search generated 15,792 and 26,586 neighbor edges including duplicates. Both still evaluated 3,072 distinct task-candidate pairs. With 10, 100, 1,000 and 10,000 ms per task the neural and deterministic feedback scores were 0/0/20/20 and 0/0/15/15. Their measured totals were 13.58 and 13.14 seconds. The former includes 0.52 seconds amortized GPU time, 1.96 seconds construction and lowering and 1.09 seconds execution with tracing. The rest includes materialization, ordering and book-keeping. Timings on shared machines are descriptive. No partial program or public success was installed on the host.

## Calibration and transfer

On eight separate calibration requests the stock and adapted small text models solved one and zero. The 7B and 14B models solved three and five. Both old numerical heads failed. The large models each solved 9/12 B tasks in the final trial. At least one text control solved 10/12. On this retrospective subset the native method solved seven and model-free feedback six. No goal was removed. The [offline bridge](bridge.py) translated 11 successful 7B and 23 successful 14B programs to numerical actions, including all nine 14B B successes. Each agreed on all 102 cases. Unsupported translations remain unverified. The old diagnostic would have scored 13 and 14 respectively. Its treatment of early exits and intermediate sums matters. The new judge still rejected two 14B public attempts for unsupported syntax or statements.

For the matched 0.5B stock condition the counts for both, native only, text only and neither were 1, 19, 0, 28. With adapted text they were 1, 19, 1, 27. The ranking model receives just the request before execution. Text receives all six examples directly and a single 220-token proposal. The numerical policy receives up to 64 attempts. It solved **zero** on its first attempt. These unequal proposal budgets and the small backbone's weakness preclude a general transfer claim. All 48 stock text predictions were unchanged after fitting the frozen-backbone heads. The matched random backbone with the same readout solved 0/2/2 of 48 across seeds.

## Diversity and correction

[Matched design](results/design.json) permuted postprocessing conditional on other regions. All field marginals agree, although opcode correlations and individual task difficulty may differ. The small cells had 10 vs 15 shapes, the large cells 10 vs 17. Mean graph lengths ranged from 61.04 to 61.61. Each head had 127,368 parameters and received 400 updates of 32 items. Only the last checkpoint counted.

| B+C correct out of 24 | Seed 20 | Seed 30 | Seed 40 |
|---|---:|---:|---:|
| 64 concentrated | 4 | 1 | 5 |
| 64 dispersed | 12 | 4 | 7 |
| 256 concentrated | 5 | 14 | 5 |
| 256 dispersed | 11 | 12 | 13 |

Greater diversity improved five of six pairs. The pooled effect was +17.36 points (task bootstrap +9.03 to +25.69, conditional on these seeds). The prespecified directional effect passed. Three seeds cannot bound optimization variance. Some heads fit only 48 of 64 training items. No best-seed substitution was made.

The original 192 development prompts yielded 192 exact drafts. A second wording for the same development tasks produced 177 public failures with no one-field public rescue. Of these, 167 changed topology across six initial shapes. We retained the actual wrong graphs and verified repairs from independent target implementations. These are supervised corrections of genuine model failures. The 218,504-parameter correction head fit all 167. The final strict neighborhood additionally audited individual opcodes and producer substitutions. Five of eight E starts qualified. Complete regeneration by the original neural ordering, local field edits, deterministic replacement, learned replacement and feedback-guided learned replacement solved 0/5, 0/5, 1/5, 0/5 and 1/5. Across all E they solved 1/8, 1/8, 2/8, 0/8 and 1/8. Local enumeration stops after 21 alternatives. The other repair policies rank whole replacement vectors excluding the initial draft. The 25% threshold failed. No claim of global irreparability follows from the local audit.

## Disconnected guest

The [independent resident policy](guest/README.md) selected 3/6 correct vs 1/6 unguided. It solved the running-total pair, the guarded index sum before zero and the stateful squared count. Each passed 96/96 hidden cases and returned respectively 70, 2 and 16 on fresh input after restart with zero additional inference. Both conditions exhausted their correction search. Neural guidance issued 1,081 trials and 3,240 probes across the six requests, against 1,292 and 3,870 without it. The two-task gain is descriptive.

One neural setup installed incorrect counting behavior. The three confirmations accepted twice the number of positive entries. A singleton negative should have returned one but returned zero. The remaining setup did not install, blocking modification. Unguided search installed three incorrect requested programs. The neural arm had no incorrect target installations but one incorrect prerequisite. Neither condition completed a live structural change. The separate mechanistic sum-to-positive-sum control did exercise replacement and rollback, including 11 interrupted phases. All 30 context, 129 fixture, 57 protection, 25 disk boot, 13 forced termination, 15 retention and 60 recovered-media checks passed. No physical hardware was used.

## Decision and infrastructure

This is a research release. The reachable finite interface enabled discovery, and the diversity result supports case F. B primarily supports case C. V21 should compare ranking and discriminating public probes on richer withheld shapes and real wording changes. Test uncertainty-aware abstention before installing or changing persistent workers. Recheck the diversity effect over more seeds. Neither another decoder iteration nor new device families are justified by this result. The preserved v19 hardware regressions remain the device evidence.

One secure A40 with 75 GB temporary disk cost approximately US$0.08770 by balance change. Boat used included credits only. The GPU was removed after verified archival. A separate public checkout at bc6704b reproduced all 48 score vectors by adapter reload and by repeating the selected fit with identical adapter digest. Both used the same A40 and cached weights. The broader GPU sweep was not independently refit. The [replay guide](README.md) distinguishes those tests from fresh CPU, guest and media checks. See [progress](PROGRESS.md) and [delegation](DELEGATION.md) for retries and provenance.
