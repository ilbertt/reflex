# V26 · The Neural Control Unit

**Qwen alone performed best on the 32 simulated event sequences, with
14 successes. No controller met the 24/32 gate.** The hybrid improved on
GS1 alone but took more calls and more time than Qwen. These are fresh
scores on an existing independent panel, not new unseen scenarios. The
new GPU comparison covers B only. The Qwen arms of A, C and D remain
unmeasured; the supplementary guest and CPU evidence below is separate.

On two supplied timer deliveries, GS1-0.8B selected dispatch and routed
the quantum to the explicitly requested worker 202 without further input.
This tests instruction routing, not discovery of a scheduling policy.
See the [guest readings and scores](results/timer.json). In the next
request it kept writing the correct value to a draft and failed to finish.
The guest did not save it. A correct intermediate decision is not a
completed objective.

The strongest positive result was in a later, **explicitly requested**
editor: GS1 chose two executable numerical graphs that continued to work
on new inputs with no scorer. It did not establish the ability to discover
when to acquire a capability, or reliably modify it.

The [protocol](RESEARCH_PLAN.md) was published at `2484cdf`, the independent
panel at `34dbbf5`, and the A/B code at `a6ffd1b`. The panel was authored
independently but visible to the integrator. Model scores never receive the
answer key. Data are synthetic. Human acceptance is outside this report.

## What ran

* **A.** Disabled 0/24 on individual blank guest disks with cold boots.
  The supplementary GS1 CPU scorer reported **0/24** in 275 completed
  calls. The [original run summary](results/blank.json) and archive digest
  survived, but Boat did not restore `/tmp` after the automatic stop.
  The individual GS1 A trajectories are unavailable for independent regrading.
  No replacement run was substituted.
  The Qwen 16/24 gate is unmeasured, not failed. The scorer compares
  structured effects. It cannot certify free prose or that a clarification
  was useful. The limited display vocabulary does not cover every authored
  answer, in particular named refusals. Do not repair responses in grading.
* **B.** GS1-0.8B on the Mac CPU got **10/32**, below the 24/32
  gate. On the simulated trajectories disabled did nothing, getting 4/32
  and missing 35 effects. Menu index zero (explicit wait) got 2/32, missing 29
  and adding 38. Uniform menu sampling (seed 2601) got 2/32, missing 30 and adding 74.
  None solved both members of a pair. This panel has arrivals and timers;
  other conditions are initial state, not independent transition types.
  See the separate real guest pilot in [GS1 analysis](GS1_ANALYSIS.md).
* **C.** Real guest R16 quanta. Release times, capacity, preferences and
  deadlines are simulated. Four runs per policy, eight jobs per run. All
  completed, throughput 32 jobs in 112 slots per policy. Four policies made zero
  inference calls. There were no voluntary idle quanta or calls made in
  the blackout slots. This does not measure OS energy or hardware wakeups.
* **D.** All six supplementary GS1 runs hit their budget during the first
  incremental turn. No trial reached an acquisition opportunity. The
  requested and unsolicited conditions never diverged. See the [failure
  traces and constraints](BEHAVIOR_MATERIALIZATION.md). A constant matching
  one example failed verification. A hand-authored
  offset graph ran 7/7 disconnected probes, a second offset change ran 6/6,
  both survived cold boot and preserved an unrelated cell. Constant replay
  got 0/7 and 0/6. This is not neural acquisition or a comparison with
  general program synthesis. In separate explicit editors the original
  grammar yielded 0/3 and the linked operand grammar 2/3 (magnitude and
  square), both 7/7 disconnected. Both attempted changes were rejected.
  Autonomous neural break-even remains unmeasured.

| Guest scheduler | Interactive p50 / p95 slots | Deadline misses / 32 | Longest service gap (slots) |
|---|---:|---:|---:|
| FIFO | 6 / 8 | 16 | 6 |
| Interactive priority | 1 / 2 | 2 | 3 |
| Earliest deadline | 1 / 3 | 0 | 3 |
| Preference and aging | 2 / 3 | 0 | 3 |
| GS1-0.8B on Boat CPU | 2 / 3 | 2 | 3 |

The [paired replay](paired.py) reconstructs gaps from release and actual
service timestamps. The original `max_wait` samples after a grant and
skips blackout slots. Recalculation gives the same maxima for these runs,
not a general starvation bound.

The first grant to diverge with an identical schedule prefix was at slot
14 of workload 0 (202 vs 201) and slot 7 of workload 1 (201 vs 202).
In both cases the grant followed the reversed preference. No preference
was inferred from a human conversation. The controller met the narrow
switching test, not a real-time scheduling target. Of 654.594 seconds,
644.164 went to 96 scoring calls. The hand-adaptive scheduler took 3.727
seconds and missed no deadlines. Earliest deadline took 2.955 seconds.
The CPU scorer therefore matched simulated throughput, **not** wall-clock
throughput. Candidate eligibility came from the host, including whether
two workers could compete at all. No Qwen scheduler was run.

### Matched reactive decisions · A40, December 20

One A40, both checkpoints resident, 32 synthetic sequences (44 events)
in fixed order per arm. The client simulated the environment and sent only
the current conditioning and alternatives or one goal for restatement.
Model processes were persistent. Service time excludes the remote command
and local client; total time includes both. Recorded arms ran sequentially
in the order below. The source was `c374449`. [Machine-readable comparison
and archive digest](results/reactive-a40.json) · [service details](GS1_ANALYSIS.md).

| Controller | Passed | Both in pair | Missed / extra effects | Calls | Total s |
|---|---:|---:|---:|---:|---:|
| Qwen 14B | 14/32 | 3/16 | 7 / 33 | 160 | 104.04 |
| GS1 0.8B | 10/32 | 2/16 | 12 / 48 | 157 | 138.96 |
| GS1 with escalation | 13/32 | 3/16 | 9 / 39 | 209 | 153.70 |
| Qwen restatement then GS1 | 9/32 | 1/16 | 13 / 42 | 174 | 236.81 |

The original disabled, first and random controls scored 4, 2 and 2 out of
32 on the same panel. They are archived controls, not GPU inferences.
GS1 reproduced the same 32 effect sequences as the Boat CPU run. Qwen
and GS1 shared seven successes, with seven Qwen-only and three GS1-only.
There were 37 hybrid handoffs in 44 events: 96 GS1 calls and 113 Qwen
calls. The hybrid gained five cases and lost two relative to GS1. It
gained one (B13a) and lost two (B02a, B12a) relative to Qwen. This is
small-panel evidence, not a general ranking. Hybrid menus also offer
explicit escalation, so this is not a pure model swap.

The only execution failure, hybrid B10b, exhausted eight calls. It counted
as a failure without retry. The frozen grader sees no final receipt and
therefore counts one missed effect and no extras for B10b. Its last
observation nevertheless shows two unwanted partial effects: dispatch
of 1 instead of 3 to worker 201, then cancellation. The 39 extras in
the table exclude those two. In a separate post-hoc diagnostic, discarding
all but the first effect per event would repair eight failed Qwen cases
and six failed GS1 cases. This is not a valid general policy: some
objectives require multiple effects. No grade was changed.

Restatement cost 32 text calls (median 2.94 s) plus 142 GS1 choices.
The model saw only the goal, not the current state or expected effects.
Restatement could change meaning: B05b lost the failed-worker condition;
B15a added a timer-reset rule. Some replies listed explicit steps already
in the original request. The text was retained, not repaired or interpreted
as a program. This arm tests the actual restatement process, not an ideal
decomposition into faithful abstract objectives.

### Reactive decisions · live Mac FP32, simulated Boat events

| Conditioning | Sequences | Both sides | Missed effects | Extra effects | Calls |
|---|---:|---:|---:|---:|---:|
| Original | 10/32 | 2/16 | 12 | 48 | 157 |
| State masked | 8/32 | 1/16 | 27 | 15 | 78 |
| Objective shuffled | 0/32 | 0/16 | 27 | 47 | 109 |
| Handles relabeled | 11/32 | 3/16 | 5 | 44 | 162 |
| Candidate order permuted | 12/32 | 3/16 | 9 | 46 | 167 |

Original-only versus masked-only: 7 vs 5. Original-only versus
objective-shuffled-only: 10 vs 0. Both-correct original pairs: B04
(armed versus unarmed) and B13 (different objectives). **The preregistered
sensitivity gate is not met.** Masking does not
hide legality or available worker handles, and it also removes result
operands from the candidate pool. Objective shuffling crosses tasks;
it is not a within-compatible-scenario permutation. The normal arm
shared a loaded process and service queue with the separate guest pilot,
not an isolated model reload. Decisions were newly scored, not replayed.
No inference about out-of-panel superiority follows.
The relabeling run retained the original ten hits and gained B14b.
Permutation gained B02a and B07b. Neither is evidence for invariance:
the actual effect sequences differed from the originals in 10 and 12
cases respectively. See [per-arm measurements](results/reactive.json).
The archived baseline menus confirm that the first entry was always wait
and reproduce each random selection from the seed. Both controls passed
B02b and B12a. The normal arm alone passed eight cases relative to
disabled; disabled alone passed B09b and B14b. `paired.py` prints the
discordant IDs for every comparison.

Many unnecessary actions were repeated notifications and waits after
successful dispatch. The simulator allows up to three effects per event;
the live session currently takes one. For the original 157 decisions
13 had only one eligible choice. Reference-mode prefix hits: zero.
Service p50/p95 2463/2634 ms, round-trip 2512/5537 ms. The latter
includes shared-service queueing. This is **not** GPU performance.
An exploratory binary stopping question caused premature completion at
allocation (0 instead of 47); it did not solve the direct-memory failure.

### Independent CPU repeat and post-hoc pair check

Freshly loaded on Boat, GS1 reproduced the same 157 selected IDs, prompts
and menus, as well as all 32 effect sequences (10 passed). This does not
assert equal probabilities. Median/p95 service time was 2668/3532 ms;
round-trip minus service was 1.01/1.76 ms over loopback, not a wide-area
network test. These are new inferences on the same panel, not new cases.

In a separate **post-hoc** regrade, we swapped the recorded trajectories
of each pair. With identical initial state and events but opposite goals,
original outcomes passed 5/12, swapped 1/12. With identical goals and
events but different states, originals passed 5/20, swapped 0/20. Output
changed in 5/6 and 8/10 pairs respectively. State changes can alter legal
choices. No controller saw a new prompt in this regrade; the original
preregistered sensitivity comparison remains unresolved.

## Engineering and product

Real QEMU checks: two workers with independent state, numerical mutations,
fault confinement, ordered edits, duplicate ticket rejection after a lost
reply, intentional repeat, cold restore, previous generation and rollback.
Direct and firmware media were built. The retained suite passed 129 fixture,
57 protection and 30 context checks plus 60 recovered-media commits.
The historical timeout remains [open](STORAGE_RELIABILITY.md).

Mac conversation, preview, confirmation retry, interrupt,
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

**Watch both films, not just the successful one.** `demo.mp4` scripts the
scores. `guided.mp4` runs live GS1 on Boat at `d309891` for 176.04 seconds,
with five scripted human messages, a one-change review limit, and automatic
approval of every proposal. It failed the user task. The guest received
allocation `26,301`, then `27,301,37`: one integer cell instead of a field
and row. No subscription was made. Neither capacity change produced a wake.
After a timeout the model installed a constant zero named “trigger” with
manual invocation, not the requested Triple. No compatible column existed
for an offline append. The exact wrong state survived restart. A separate
no-model replay confirmed all three revisions and invoked the constant.
The early UI incorrectly said “Nothing saved yet” beside the saved value;
the corrected cold client displays “No records yet” and “Memory: 37”.
Keep the original film as evidence of this error.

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

The public CPU release at `ad23ab1` also had its 39 assets verified and
regraded in a fresh anonymous Boat checkout. The guest build inputs
(`guest/build.py`, `guest/system.sh`, `guest/actions26.inc`, `guest/state26.h`
and the predecessor experiment sources) did not change from `9b26842`
through the A40 comparison. The ELF and UEFI digests in that rebuild
receipt match `results/images.json`. This does **not** extend the earlier
Boat checks to later changes in the host, controller or evaluator. No
fresh Boat clone of the final tag is claimed. The reactive archive was
replayed separately from recorded scores, not regenerated on a second GPU.

## Research questions

| Acceptance gate | Evidence to date |
|---|---|
| Recurrent observation, checked direct mutation, independent workers, cold storage | Exercised on the emulated guest; not on physical hardware |
| Exactly-once acknowledged writes, interrupted work, pure questions | Passed in the tested fault and fixture cases, not a universal proof |
| Blank-workspace objectives | GS1 supplementary 0/24 (monitor only); primary Qwen not measured |
| Reactive behavior, state/objective sensitivity | Best A40 arm 14/32; GS1 10/32 on all three devices; original sensitivity gate not established |
| Scheduler adaptation | Switched on both paired workloads; two missed deadlines versus zero for EDF |
| Materialization and objective change | Explicit linked editor 2/3, modification 0/2; no autonomous acquisition |
| No-inference execution and reuse | Both installed graphs correct on 14/14 total held-out inputs each across two suites; correctness-matched crossover undefined |
| Matched GS1/Qwen latency, hybrid benefit | Qwen faster in the tested configuration; neither split beat Qwen on B |
| Interaction and independent acceptance | Scripted sequence passed; guided live objective failed; no private rating or general zero-false-claims result |

1. **New neural decisions:** selecting a quantum grant and routing it to
   the named worker; allocation, destination and write-value selection in a draft.
2. **Direct state:** yes. The guided controller saved 37 to a cell without
   constructing a program. That was the wrong representation for a record.
3. **Without new human input:** yes on the paired real timer deliveries.
   The objective and event source were supplied.
4. **Unexpected change:** responded to preference reversals in both paired
   synthetic workloads. General adaptation is unproved.
5. **Effective resource management:** all jobs completed, but two misses
   and substantial CPU latency versus zero misses for two hand policies.
6. **GS1 versus Qwen:** on the same A40, GS1 used 3.33 GB at load
   versus 29.54 GB for Qwen, but took 1091 ms versus 66 ms for the
   median short two-option decision. Both got all ten labels right.
   On actual B choices, median service was 271 vs 75 ms and GS1 solved
   four fewer sequences. This is a memory advantage, not a latency or control-accuracy win.
   See the [conditions and cache caveat](GS1_ANALYSIS.md).
7. **Deliberation split:** escalation improved on GS1 by three cases
   but trailed Qwen by one and used 49 more calls. Restatement lost a
   case relative to GS1. Neither split reduced elapsed time here.
8. **Acquisition:** two requested model-authored graphs generalized on the
   measured inputs, but no successful transition from repeated incremental
   work to autonomous installation occurred.
9. **Manual semantics:** developers define primitives, compatible operands,
   source spans, scopes, expression traversal, clocks, safe defaults,
   permission and replay policies, and task generators and judges. See
   [control boundary](NEURAL_CONTROL_UNIT.md). A legal menu leaks information
   even when explicitly visible state is masked.
10. **Closer?** Yes in the narrow sense of a real neural dispatch path and
    direct guest operands. No evidence yet that the system can replace
    a general scheduler, reason reliably about persistence or acquire
    arbitrary applications on its own.
