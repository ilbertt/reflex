# Reflex v16 · control flow, persistence and transfer

**The machine can execute more than the model can propose.** All eight numerical witnesses passed. Five of those eight goals had a solution in the learned scan generator's search space. Qwen2.5-Coder 7B solved 15 of 16 requests in the restricted Python diagnostic. Its native embedding readout solved zero, even with eight attempts. The strongest native result was a deterministic lexical ranker with example feedback at 8/16. The transfer hypothesis failed for this readout.

**The systems milestone passed under emulation.** A disconnected graphical guest created two reports and two numerical worker programs over imported cash records. It survived a controlled nonterminating computation, an abrupt QEMU kill and a cold boot with 21 invocations pending. The restored machine handled new input with no model forwards.

[Measured results](results/metrics.json) · [Preregistration](ARCHITECTURE.md) · [Interactive guide](README.md) · [Release](https://github.com/ilbertt/reflex/releases/tag/native-modality-v16-evidence)

## What is actually general

The [expressiveness audit and R16 v1 specification](abi/README.md) separate trusted platform capabilities from the rows a program controls. R16 retains the family of four-word numerical packets. Its register schema adds backward jumps, signed division and remainder, recursive calls, staged effects and generational references to variable-size i32 or byte arrays. A numerical witness can sort a scratch copy, search a byte string, call another routine or update its state. This is bounded interpretation in trusted C. An R16 program cannot access device ports, machine addresses, its verifier, executable pages or model parameters. The v15 scalar compiler and CPL3 path are still distinct.

One program has 96 rows, 16 registers per frame, at most 16 live frames, eight scratch arrays of up to 64 elements, a 64-element input and one explicit persistent scalar. Arithmetic is checked signed i32 with wider intermediate calculations. Traps discard staged mutations. The host tests used 3,019 cases with 2,481,574 charged rows, including 325 randomized rounds and native C oracles. All eight independent witnesses passed 64 hidden cases each. Even the costliest test witness ran in 20,936 rows. A guest background scan has a separate 4,096-row limit. There is no claim of unbounded computation or general arbitrary program generation.

## Pretrained experiment

The independently authored [panel](study/PROTOCOL.md) contains two phrasings per task. Each functional verdict requires 64 correct returns, correct retained state and no unintended input mutation. The GPU produced fresh BF16 features and separate greedy diagnostic generations with pinned [0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) and [7B Coder](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct/tree/c03e6d358207e414f1eca0bb1891e29f1db0e242) checkpoints. Both fit an A40. Peak allocated memory was 1.26 and 15.47 GB respectively. In two batches of eight, generation took 8.26 and 3.90 seconds for 2,288 and 553 generated tokens. Feature extraction across 16 requests and 130 fragments took 2.52 and 1.77 seconds. These timings exclude downloads and model loading. Token counts and response formats differ.

| Text diagnostic | Correct | Wrong | Unsupported | Runtime failure |
|---|---:|---:|---:|---:|
| Original backbone family, 0.5B | 0 | 0 | 16 | 0 |
| Coding specialist, 7B | 15 | 1 | 0 | 0 |

The smaller model routinely changed the signature or returned prose. Its zero measures adherence to this diagnostic contract and the accepted syntax. It does not show that the model lacks every underlying algorithm. The larger model failed the alternate inversion-count request after passing five cases. No extraction retries or manual repairs. Generated text entered only a restricted offline syntax-tree evaluator. It never entered the guest or native training.

### Native results

The small deployed policy learns a separate sparse integer classifier per axis on atomic phrases. The pretrained pilot applies independent centered cosine prototype readouts to frozen mean-pooled hidden states. Numerical fields select reduction, filter, transform and state. A fixed compiler emits the loop, checked operations and jumps. This is a limited adapter. It does not exercise autoregressive instruction emission, and the 7B network is not in the boot image.

| Readout | Raw first correct | Guarded first correct | Interactive correct | Wrong installs | Abstained | Replies | Original / alternate correct |
|---|---:|---:|---:|---:|---:|---:|---:|
| v15 scalar projection | 0 | 0 | — | 0 | 16 | 20 | 0 / 0 |
| Literal fragments | 6 | 6 | 8 | 0 | 8 | 34 | 5 / 3 |
| Guest compact | 5 | 5 | 6 | 0 | 10 | 35 | 4 / 2 |
| 0.5B hidden states | 0 | 0 | 2 | 0 | 14 | 27 | 1 / 1 |
| 7B hidden states | 0 | 0 | 0 | 0 | 16 | 24 | 0 / 0 |

The v15 row uses guarded first-choice results, as that controller has no eight-program R16 path. It selects a v15 tuple with the original policy and runs its scalar projection on X with Y zero and KEY one. The [matched R16 trials](native/EVALUATION.md) keep up to eight choices and ask for up to three complete output/state pairs. Raw choices are unverified. No hidden examples enter admission. Interactive reuse of three unit-tested subroutines through CALL and RET left success counts unchanged. Helper use is a separate offline experiment. It does not establish a memory advantage.

**Where the gap occurs.** Exhaustive offline screening of the 120 scan tuples covers positive sums, negative counts, squared totals, minima and a stateful balance. Inversion counting, a line-feed byte test and the middle order statistic require behavior outside that grammar. This accounts for six requests. The other ten failures of the 7B adapter occurred before verification. None of its top-eight lists contained a successful program. No invalid-encoding or candidate runtime failures explain these misses. The compact and lexical lists included valid solutions for six and eight requests respectively. Feedback rescued one and two first-choice errors. Zero wrong installations at zero coverage earns no precision claim. With 16 requests, descriptive differences are exploratory. The comparison also changes interface and useful built-ins. A Python sorted call is much cheaper to describe than explicit ordering logic.

**Next experiment.** Preserve this panel for regression. Train a structured readout on disjoint, generated execution traces for branch targets, typed register references, allocation sites and call edges. Compare frozen versus adapted token-level features with the same grammar and fuel. First verify row and reference correctness with supplied algorithms, then remove those hints and measure full execution on independently held-out programs. Separate syntax validity, proposal coverage and intent. Spending more on model size alone has no demonstrated payoff here.

## Storage and concurrent use

The [volume](storage/README.md) has two alternating checkpoint slots. Each holds a header and up to 128 sectors. The guest verifies a marker and exact device size before accepting writes. It invalidates the target, flushes, writes the body, flushes, publishes the checksummed header and flushes again. A snapshot holds 57,416 payload bytes including reserved context capacity. The two slots occupy 132,096 bytes of a 4 MiB virtual disk. Storage is synchronous at a trusted action boundary. The neural computation can change its own staged scalar state. It has no raw sector capability.

* The first barrier test exposed that a mismatched checkpoint size could hide both valid slots. The corrected store refuses that case before writing. Both the independent write-cache harness and the 2,576-scenario torn-sector/error suite passed.
* Across 25 disk boots, 13 forced terminations tested unpublished records, proposed and accepted objects, dependency changes, commit interruptions and rollback. Stages 1–3 exposed generation one. Stages 4–5 exposed generation two. At stage four either complete generation was allowed because the publication flush was pending. A damaged latest record fell back to the older one. Two damaged copies loaded no workspace.
* Median crash-suite boot was 647 ms, mount and validation 31.1 ms, and commit 28.3 ms. Four explicit reads took 23.1–48.6 ms. These are QEMU process interruptions plus simulated torn sectors. Actual drive caches, brownouts and arbitrary hardware failure remain untested.

The two workers share read access to table 0 and retain independent plans, results, errors and state. The live readout emits a numerical tuple, compiled to R16 without an intermediate text program. One user answer tests the proposal and a table revision guard protects the commit. This weaker live confirmation is distinct from the three-example study. Changing an active task requires a clear queue and no armed alarm. There is no general application sandbox, persistent heap, multithreaded kernel or preemption inside a VM invocation. The scheduler uses one bounded invocation as a quantum. Alarm ticks advance while active. Explicit sends transfer a scalar to an idle recipient.

The measured pool used 3,212 bytes. Default equal service and explicitly requested equal service both completed 2,400 invocations per worker. First and second preferences assigned 3,600 versus 1,200 and the reverse, exactly preserving pending work at the edit. Jain's completion-share index was 1.0 versus 0.8. The scheduler enforces the weights mechanically. The model chose the requested policy on three of three independent prompts. Throughput on deliberately stepped batches ranged from 463k to 474k tiny invocations/s. Autonomous operation during the graphical rule change completed 1,717 jobs in 2.94 s with median refresh 1.43 ms. Serial status median moved from 0.60 ms paused to 0.63 ms backlogged. No scheduling speed advantage is claimed.

## Integrated result and limits

The recorded guest acquired its three arithmetic leaves, imported signed cents, generated net and flagged reports and created two concurrent programs. A count of even receipts and sum of squares of even payments require variable-index loops and remainder beyond the old template. The jobs were requested independently. They took 1.58 and 1.43 seconds including automated typing and one answer each. Report creation and modification took 2.75–3.08 seconds each including three answers. The test driver supplied human inputs and checks. It did not send program rows, request a host snapshot restore or implement the application.

A deliberately nonterminating test job exhausted fuel and retained its last good state. Its sibling serviced four requests. A forced kill after generation two preserved the data, both worker programs, 9 and 12 pending invocations, the paused flag and the second-worker preference. Cold boot took 859 ms with 38 ms of disk recovery. After draining and appending, the two reports showed 1,445 and 700 cents. The workers returned 6,400 and 4. No inference ran after recovery. OVMF independently booted a copy of generation three in 13.53 seconds, recovered the same results and persisted generation four. Mapped kernel span was 521,146,368 bytes including 507,985,804 weight bytes.

The legacy panel retained its original eight-arm counts and both graphical workflows passed. Other checks included 129 fixture, 57 production, 30 worker-context and 13 graphical safety checks. Timings are emulated. No HP hardware was accessed. The strongest remaining usability limitations are single-example confirmation, explicit saves, one shared input table, fixed view types and the gap between the full VM and learned generator.

The [release](https://github.com/ilbertt/reflex/releases/tag/native-modality-v16-evidence) carries the clean-checkout receipt separately. The replay verifies fresh builds, restored evidence, independent rescoring and fresh system behavior. It does not regenerate the pretrained GPU samples. Account-level billing and operational logs are kept private.
