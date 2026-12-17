# V26 · engineering checkpoint, not a final model comparison

The real GS1-0.8B head twice selected a guest worker from observations, with
no intervening user input. This is a narrow positive finding. In the next
request it kept writing the correct value to a draft and failed to finish.
The guest did not save it. A correct intermediate decision is not a
completed objective.

The [protocol](RESEARCH_PLAN.md) was published at `2484cdf`, the independent
panel at `34dbbf5`, and the A/B code at `a6ffd1b`. The panel was authored
independently but visible to the integrator. Model scores never receive the
answer key. Data are synthetic. Human acceptance is outside this report.

## What ran

* **A.** Disabled 0/24 on individual blank guest disks with cold boots.
  The Qwen 16/24 gate is unmeasured, not failed. The scorer compares
  structured effects. It cannot certify free prose or that a clarification
  was useful. The limited display vocabulary does not cover every authored
  answer, in particular named refusals. Do not repair responses in grading.
* **B.** Fresh GS1-0.8B on the Mac CPU got **10/32**, below the 24/32
  gate. On the simulated trajectories disabled did nothing, getting 4/32
  and missing 35 effects. Always first (explicit wait) got 2/32, missing 29
  and adding 38. Random valid decisions got 2/32, missing 30 and adding 74.
  None solved both members of a pair. This panel has arrivals and timers;
  other conditions are initial state, not independent transition types.
  See the separate real guest pilot in [GS1 analysis](GS1_ANALYSIS.md).
* **C.** Real guest R16 quanta. Release times, capacity, preferences and
  deadlines are simulated. Four runs per policy, eight jobs per run. All
  completed, throughput 32/112 jobs per slot. Four policies made zero
  inference calls. There were no voluntary idle quanta or calls made in
  the blackout slots. This does not measure OS energy or hardware wakeups.
* **D.** A constant matching one example failed verification. A hand-authored
  offset graph ran 7/7 disconnected probes, a second offset change ran 6/6,
  both survived cold boot and preserved an unrelated cell. Constant replay
  got 0/7 and 0/6. This is not neural acquisition or a comparison with
  general program synthesis. Neural break-even remains unmeasured.

| Guest scheduler | Interactive p50 / p95 slots | Deadline misses / 32 | Max consecutive unserved slots |
|---|---:|---:|---:|
| FIFO | 6 / 8 | 16 | 6 |
| Interactive priority | 1 / 2 | 2 | 3 |
| Earliest deadline | 1 / 3 | 0 | 3 |
| Preference and aging | 2 / 3 | 0 | 3 |

The hand-adaptive policy reacts to preference reversal but does not beat
earliest deadline here. This is a strong baseline, not a neural result.

### Reactive decisions · fresh Mac FP32, simulated Boat events

| Conditioning | Sequences | Both sides | Missed effects | Extra effects | Calls |
|---|---:|---:|---:|---:|---:|
| Original | 10/32 | 2/16 | 12 | 48 | 157 |
| State masked | 8/32 | 1/16 | 27 | 15 | 78 |
| Objective shuffled | 0/32 | 0/16 | 27 | 47 | 109 |
| Handles relabeled | 11/32 | 3/16 | 5 | 44 | 162 |
| Candidate order permuted | 12/32 | 3/16 | 9 | 46 | 167 |

Original-only versus masked-only: 7 vs 5. Original-only versus
objective-shuffled-only: 10 vs 0. Both-correct original pairs: B04
(armed versus unarmed) and B13 (different objectives). The narrow
sensitivity gate passes at these point estimates. Masking does not
hide legality or available worker handles, and it also removes result
operands from the candidate pool. Objective shuffling crosses tasks;
it is not equivalent to changing only the user's preferred worker.
No inference about out-of-panel superiority follows.
The relabeling run retained the original ten hits and gained B14b.
Permutation gained B02a and B07b. Neither is evidence for invariance:
the actual effect sequences differed from the originals in 10 and 12
cases respectively. See [per-arm measurements](results/reactive.json).

Many unnecessary actions were repeated notifications and waits after
successful dispatch. The simulator allows up to three effects per event;
the live session currently takes one. For the original 157 decisions
13 had only one eligible choice. Reference-mode prefix hits: zero.
Service p50/p95 2463/2634 ms, round-trip 2512/5537 ms. The latter
includes shared-service queueing. This is **not** GPU performance.
An exploratory binary stopping question caused premature completion at
allocation (0 instead of 47); it did not solve the direct-memory failure.

## Engineering and product

Real QEMU checks: two workers with independent state, numerical mutations,
fault confinement, ordered edits, duplicate ticket rejection after a lost
reply, intentional repeat, cold restore, previous generation and rollback.
Direct and firmware media were built. The retained suite passed 129 fixture,
57 protection and 30 context checks plus 60 recovered-media commits.
The historical timeout remains [open](STORAGE_RELIABILITY.md).

Mac conversation, preview, confirmation retry, pointing controls, interrupt,
disconnection, saved calculation, undo and reconnect were exercised using
scripted scores and a real guest. The 32.8-second Boat recording has ten
checkpoints and a cold guest restart. No private acceptance or unconstrained
model conversation is implied. The first take stopped at an inspector wait
that violated CSP; the second uses a locator, not weaker security.

The [actual local GS1 launcher attempt](results/mac-request.json) had no
fixture or supplied schema. “Remember the reading 12.” produced one equality
and seven multiplications before the 90-second deadline, with 32 completed
decisions and zero committed changes. The UI reported a limit, not a save.
The optional discussion model was not connected.

## Reproduction scope

An anonymous Boat clone at `9b26842cf69e74f08212fe55d652112e385da4d9`
rebuilt ELF and UEFI byte for byte, ran the legacy and new guest suites
and repeated the scripted browser sequence. A second public checkout at
`49b6f97de4078c7a82645f2dc729174ff059c6df` restored that bundle and
repeated the newer session checks, browser and deterministic controls.
See `replay-verification.json` and `recheck26-verification.json` in the
evidence manifest. They do **not** attest to fresh Qwen, GS1, human
acceptance or GPU runs. The separate Boat CPU model pilot used the same
native checkpoint as the Mac. The interrupted Mac scheduling attempt is
archived separately and excluded from complete policy comparisons.

## Research questions

1. **New neural decisions:** whether to grant a quantum and which worker to
   advance; allocation, destination and write-value selection in a draft.
2. **Direct state:** yes for volatile execution and speculative memory; no
   completed direct save in the original neural pilot.
3. **Without new human input:** yes on the paired real timer deliveries.
   The objective and event source were supplied.
4. **Unexpected change:** not established by a scripted preference reversal.
5. **Effective resource management:** not established by isolated grants.
6. **GS1 versus Qwen:** no validated latency, accuracy or efficiency win.
7. **Deliberation split:** implemented as separate channels and optional
   handoff; no measured advantage yet.
8. **Acquisition:** checked installation and disconnected execution work;
   autonomous generalization by a model is not yet demonstrated.
9. **Manual semantics:** developers define primitives, compatible operands,
   source spans, scopes, expression traversal, clocks, safe defaults,
   permission and replay policies, and task generators and judges. See
   [control boundary](NEURAL_CONTROL_UNIT.md). A legal menu leaks information
   even when explicitly visible state is masked.
10. **Closer?** Yes in the narrow sense of a real neural dispatch path and
    direct guest operands. No evidence yet that the system can replace
    a general scheduler, reason reliably about persistence or acquire
    arbitrary applications on its own.
