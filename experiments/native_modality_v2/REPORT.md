# Reflex Native Modality v2

**The validation-selected direct native model passed 15/19 held-out programs with seed 42 and 12/19 with seed 91.** Assembly trained on the same programs for the same 1,000 updates passed 5/19 and 12/19. Assembly's own seed-42 validation selection gave a 600-update checkpoint. Carrying that choice across seeds gave 12/19 and 9/19. Both representations scored 0/14 on the two unfamiliar application families. The native advantage is limited to this familiar-family panel.

| Greedy condition | Seed 42, familiar /19 | Seed 91, familiar /19 | Unfamiliar /14 per seed |
|---|---:|---:|---:|
| Direct native, 1,000 updates | 15 | 12 | 0, 0 |
| Matched assembly, 1,000 updates | 5 | 12 | 0, 0 |
| Validation-selected assembly, 600 updates | 12 | 9 | 0, 0 |

All 15 seed-42 successes produced machine images absent from the supervised training pools. All matched a reference encoder's image. The successes included all eight minimum-meter requests, all four product-plot requests, and three of seven XOR-routing requests. The second seed passed the same eight meters and four plots and zero routers. Against the 600-update assembly control, all 12 of its successes were also native successes at seed 42. The three additional successes came from routing different source/index bindings. The nominal task-level Wilson interval for 15/19 is 56.7%–91.5%. The variation across three related groups and two seeds limits inference about a wider population. [Paired records and group-level results](results/metrics.json) · [Image identity audit](results/image-novelty.json)

Among the five seed-42 tasks both equal-budget models solved, native needed 61.8 autoregressive passes on average and assembly needed 104. Across the 12 successes shared with the 600-update assembly control the means were 59.0 and 92.3. On the full 19-task panel they were 56.8 for native and 91.5 for equal-budget assembly. These are active neural decoding steps per request. Batch call counts observed by the transformer hook are reported separately.

## What v1 measured

The historical 15/24 assembly and 5/24 native scores came from a deterministic 100-update pilot with 12 training prompts and 12 validation prompts. At 400 updates, the v1 assembly model passed 25/30 systematic tests and native passed 24/30. Both failed all 18 tests in the withheld reaction family. The v2 benchmark introduces fresh application laws, so its denominators and task difficulty differ from both historical panels.

On the 39 v1 validation programs, native linked all 39 but failed the behavior check on 12. Each of those 12 first diverged on an opcode, after a median of 27 correct numerical IDs. With reference prefixes, native predicted 589/603 opcodes, 589/589 registers and 108/108 branch references correctly. The grammar fixed one immediate digit and zero opcode decisions. Across 1,722 archived attempts, we made 238 eligible one-symbol interventions at the first divergence, retaining each generated suffix. Twenty-five rescued behavior. Only one of ten eligible opcode replacements rescued a step-400 validation program. A wrong initial decision often accompanied further incorrect logic. These results motivated training interventions for operation choice and program composition. The v1 grammar and kernel stayed in service. [Failure records, anchor analysis and executable interventions](diagnosis/README.md)

## Programs and measurement

The installed pi subscription exposed Kimi K3.1 Pro. Its tools-disabled review of a generic methodology question informed the compute-matching and holdout controls. Repository analysis, generation labels, measurements and verification ran locally or on the experiment-owned GPU.

The common training pool has 445 distinct machine images, including 92 new training applications. A separate 19-program validation set selects checkpoints. The 19 held-out programs cover three new algorithms in familiar families. A further 14 programs cover two families absent from training. The 52 reserved programs represent nine algorithm groups. Within a group, variants share implementation structure. Their median nearest-training similarity is 0.900 after normalizing operands. The familiar-family result measures local transfer. The family cohort tests a larger structural change. For each of the 144 new applications, both reference encoders passed an independent Python state-and-framebuffer specification. An optional auxiliary training pool adds 96 executable compositions, each with a distinct opcode sequence and no exact structural match in the reserved tasks. [Corpus and leakage audit](data/README.md) · [Practice programs](transfer/README.md)

All arms use Qwen2.5-Coder-1.5B-Instruct at its v1 revision, frozen base weights and rank-eight attention LoRA. The numerical arm scores 807 rows and trains 2,217,367 parameters, compared with 2,179,072 for assembly. All arms use batch size four and the same sampler within a seed. We recorded target tokens, padded input tokens, GPU memory and optimization time. The 65,000-target-token comparison uses the first complete minibatch to cross the threshold. Matching this count leaves differences in target vocabulary, padded sequence length and output projection cost.

The migration arm trains on assembly for ten updates, replaces operation spans with numerical opcodes for twenty, replaces direct register spans as well for thirty, then trains exclusively on full numerical programs. Memory address expressions, constants and labels migrate at that final switch. During the mixed stages, each training label is scored by its designated head, and the prompt already uses the native-mode boundary. The deployed model emits integers using only the numerical output head. V1 already initialized both input and output rows semantically. Separate random-anchor and early native-interleaving controls probe initialization and schedule sensitivity. [Curriculum](curriculum.py) · [Training implementation](train.py)

Every final evaluation uses the same tasks, limits and independently checked behavior. A success requires a completed model response, construction of an executable and agreement with all observed state, pixels and frame statuses. Native generation disables text decoding, assembly parsing and mnemonic reconstruction. A hook counts actual transformer calls. The reported stochastic pass@3 counts tasks with any passing output among three stochastic samples and excludes the greedy output. The singleton latency panel times prompting, generation and construction for six prespecified test tasks. Batched timings include waiting for other requests. Latency to executable is conditional on successful construction. The runtime here is Unicorn.

## Validation and selection

| Common training pool | 100 updates | Approximately 65,000 targets | 300 updates |
|---|---:|---:|---:|
| Assembly | 2/19 | 2/19 | 4/19 |
| Direct native, semantic anchors | 0/19 | 7/19 | 5/19 |
| Progressive native, semantic anchors | 0/19 | 5/19 | 3/19 |
| Progressive native, random anchors | 0/19 | 0/19 | 2/19 |

Direct semantic training advanced from the initial screen. The two independent 1,000-update native runs passed 7/19 and 6/19 validation requests. At 600 updates they scored 0/19 and 7/19. Assembly at 600 updates scored 11/19 and 3/19, falling to 0/19 and 2/19 at 1,000. The chart follows the same validation tasks at every checkpoint. Validation losses use different target vocabularies across the two methods. [Frozen screening records](results/validation-frozen/) · [Raw learning curves](results/training/)

![Validation functional passes and loss by optimizer update for both seeds](results/learning-curves.png)

The initial tape builder exposed collisions between distinct reference behaviors. We strengthened the inputs using reference programs and preserved every original screening output. Before promotion, every screening attempt was graded against the frozen tapes. The two follow-up model selections use validation behavior with shorter mean generation length and then arm name as tie-breakers. Equal-update and independently validation-selected assembly controls address different comparisons. The final held-out labels had no role in training, checkpoint selection or generation.

| First 300 updates, seed 42 | Update at token match | Targets at crossing | Optimization seconds | Target IDs/s | Peak allocated GiB |
|---|---:|---:|---:|---:|---:|
| Assembly | 167 | 65,418 | 88.0 | 1,344 | 9.64 |
| Direct native | 249 | 65,073 | 71.6 | 1,093 | 8.32 |
| Progressive semantic | 217 | 65,054 | 74.7 | 1,160 | 9.53 |
| Progressive random | 217 | 65,054 | 76.3 | 1,136 | 9.53 |

Across 1,000 seed-42 updates the direct native arm processed 265,645 targets in about 242 optimization seconds. Assembly processed 401,701 targets in about 298 seconds. The optimization clock includes the forward, backward and optimizer update, with a CUDA synchronization each step. Setup, validation, checkpoint I/O and deployment also contribute to the billed Pod lifetime.

## Execution feedback

The seed-42 selected native checkpoint generated once greedily and three times stochastically on each of 72 training requests. Greedy execution passed 65/72. At least one of the three stochastic samples passed on 66/72. An admission check rebuilt successful images and ran additional seeded tests. It admitted 66 distinct generated references and six verified corrections for unsolved requests. All 72 resulting targets were existing supervised labels. This made the replay continuation a test of reweighting those labels. The equal-length continuation on the ordinary training pool provides its control.

A second paired test asked whether the execution failures themselves identify helpful training examples. For each seed, 11 prompts had a completed, linked image producing an independently confirmed wrong result. The hard-case arm repeated each of those references eight times in the additional pool. Its control used the same multiplicity and number of randomly selected prompts from the same 72 requests. Both received 100 updates from the same checkpoint and optimizer state within each seed. The two pools overlapped on two prompts for seed 42 and one for seed 91. Selection of the published native model was fixed independently of this secondary comparison. [Admissions and per-attempt audits](results/feedback/)

## Held-out comparisons and limitations

| Model or intervention | Held-out programs /19 | Held-out families /14 |
|---|---:|---:|
| Unmodified Qwen, published chat format | 0 | 0 |
| V1 deterministic 100-update assembly / native | 0 / 0 | 0 / 0 |
| V1 primary 400-update assembly / native | 0 / 0 | 0 / 0 |
| V2 300-update assembly / direct semantic native | 12 / 8 | 0 / 0 |
| V2 300-update progressive semantic / progressive random | 6 / 0 | 0 / 0 |
| V2 300-update interleaved semantic / direct random | 12 / 0 | 0 / 0 |
| V2 1,000-update progressive semantic, seed 42 | **18** | 0 |
| V2 1,000-update native with 96 practice programs, seeds 42 / 91 | 4 / 3 | 0 / 0 |
| Assembly with identical practice programs, seeds 42 / 91 | 4 / 12 | 0 / 0 |
| Direct native +100 supervised / +100 verified replay, seed 42 | 8 / 12 | 0 / 0 |
| Hard-case / random correction, seed 42 | 4 / 10 | 0 / 0 |
| Hard-case / random correction, seed 91 | 12 / 12 | 0 / 0 |

**The highest observed held-out score was 18/19 from long progressive migration.** This arm passed 4/19 on validation, below the selected direct model's 7/19. Its 18/19 is a single-seed exploratory result. At 300 updates, interleaving two full-native responses into every early batch brought held-out performance up to 12/19 from the original schedule's 6/19. The direct model's improvement over the v1 models includes training on 92 examples from three new familiar families. The matched v2 arms isolate representation effects on the same applications.

The seed-42 selected native model passed 15/19 greedily, 15/19 on the first stochastic sample and 15/19 with an execution oracle selecting from three stochastic samples. Matched assembly scored 5/19 greedily and 10/19 with three samples. Assembly's own 600-update checkpoint scored 12/19 greedily, 9/19 on the first stochastic sample and 13/19 with three samples. Neither sampling nor feedback yielded a verified program from either unfamiliar family.

The native feedback continuation gained four passes against the same 100 extra supervised updates but lost three relative to its starting model. Failure-targeted corrections underperformed random reweighting at seed 42 and tied at seed 91. The extra 96 practice programs also reduced native held-out success at both seeds. These interventions provide no replicated gain in single-generation reliability. [Complete attempts](results/final/) · [Feedback evidence](results/feedback/)

Among the 42 greedy unseen-family attempts from direct native (both seeds) and long progressive native, 41 linked. None copied a complete training opcode sequence or image. All 18 key-history attempts first missed the same AND mask. Each of the 24 ring-recorder attempts first diverged on a register or a memory operand near the beginning. This distinguishes the observed family-transfer failure from copying a complete training program. [Per-attempt family diagnosis](diagnosis/results/v2-family.json)

## Latency, field accuracy and the live terminal

For six fixed test requests issued individually on the A40, median time from prompt to linked executable was **1.127 s native, 1.759 s matched assembly and 1.789 s validation-selected assembly**. All three models linked all six. They passed six, two and four functional tests respectively. Median native neural generation took 1.125 s and numerical construction took 0.097 ms. Equal-budget assembly generation took 1.753 s and construction took 5.240 ms through the upstream assembler. [Singleton timing records](results/latency/)

On gold prefixes for all 19 new validation programs, the selected native model predicted 239/251 operations, 263/267 registers and 47/47 immediate digits. The 300-update direct and progressive semantic models predicted 231/251 and 235/251 operations respectively. Progressive random reached 209/251. The 600-update assembly control predicted 241/255 operation subwords correctly. Correct local symbol predictions still leave important program-level choices unresolved. [Field predictions and losses](results/fields/)

A fresh generation for a held-out XOR memory router emitted **56 numerical IDs**. It installed in 2.74 ms after a 1.457 s generation call, passed 20 verification frames, and ran independently. The edit model emitted a six-ID read of A. The terminal returned its current value of 1 in a numerical observation, and the model generated an eight-ID write setting A to 7. A stale repeat was refused. A separate process resumed three verified frames without model inference. At pixel (1,0) the five observed word values were 1, 0, 7, 0 and 7. Two of the three resumed frames differed from the unedited counterfactual. This example was chosen from successful held-out generations after evaluation. It exercised a familiar absolute write and demonstrates the observation interface. The absolute-write request leaves open whether the model used the observed value to choose its output. [Fresh generation and transaction record](results/demos/v2.memory_router.toggle.B.A/verification.json)

**The learned editor failed all 12 held-out modifications.** It chose the correct word offset in every case but produced 63 when asked for 6, and 1 when asked for 11 or 19. These three requested constants are absent from v1 control training. The kernel applied structurally valid but semantically wrong values on disposable test applications. A version check protects state consistency and cannot ensure that a generated value implements the user's request. [All held-out edit attempts](results/modifications.jsonl)

All 340 original passing attempts across 32 final cohorts survived three additional independently seeded hidden tapes. These attempts represented 43 distinct task/image pairs. All 1,353 final attempts, including the failures, are available for replay. [Additional execution tests](results/stress.json)

## Reproduction, budget and next milestone

A fresh Git export on the A40 regenerated the same 56 program IDs, machine image, read and write as the original live demo. All ten portable exports matched every learned tensor and their checkpoint's fresh output on a fixed validation prompt. Native exports reproduced both anchor tables while the bundled loader had mnemonic and tokenizer construction disabled. An independent 100-update direct training process reproduced all 227 learned tensors, its optimizer and sampler state, and the complete numerical training trace exactly. Separate seed-91 measurements address robustness across initializations. [GPU verification](results/reproduction/clean-linux.txt) · [Export comparison](results/reproduction/exports.json) · [Determinism](results/reproduction/determinism.json)

The clean Mac checkout passed 90 ABI tests plus 31 subtests, 80 v1 tests and 26 v2 tests. It rebuilt both verified datasets and replayed the v1 and v2 evidence. The 35 v2 training checkpoints and two historical controls were copied to local compressed archives and verified against their 37 individual Pod-side hashes. The fresh verification pilot has its own local archive. Ten portable inference adapters are tracked in Git. [Replay log](results/reproduction/clean-mac.txt) · [Kernel tests](results/reproduction/kernel-tests.txt) · [Optimizer archive digests](results/reproduction/local-backups.json)

One A40 ran for 82 minutes 2 seconds at $0.59/hour with 45 GB of temporary storage. The Pod was deleted after copying the outputs. The final inventory contained zero Pods, network volumes and global volumes. V1 had posted $0.431872. RunPod posted $0.806627 for the v2 GPU and $0.008565 for storage, for a v2 total of $0.815192. Cumulative charges were $1.247064, leaving $3.752936 from the approved $5. [Provider measurements and billing](results/infrastructure.json) · [RunPod storage pricing](https://docs.runpod.io/pods/pricing)

**Next milestone.** Preregister a three-seed, 1,000-update comparison of direct and progressive semantic training on a new family-disjoint benchmark. Add independent algorithm groups before adding numerical variants. The 18/19 progressive result and its 4/19 validation score make the choice of development families consequential. Include an unseen-integer edit split and require the generated field and value to agree with the requested change before counting a personalization success.
