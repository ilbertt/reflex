# Reflex Personal | results

**The numerical controller completed 21 of 24 seeded sessions. It changed all six requested schedules without rewriting a calculation.** The private usefulness trial is pending. A historical workload exposed an incorrect installation despite the new panel having none.

[Try it](QUICKSTART.md) · [Watch the live run](https://github.com/ilbertt/reflex/releases/download/native-modality-v25-evidence/reflex-personal.mp4) · [Protocol](RESEARCH_PLAN.md) · [Metrics](results/metrics.json) · [Independent replay](https://github.com/ilbertt/reflex/releases/download/native-modality-v25-evidence/clean-checkout-verification.json)

## Engineering and product

On the Mac the launcher booted an emulated guest and connected to the actual 14B service. Scripted requests through the same HTTP interface as the browser created an Amount field, summed 41 and 9, then subscribed the same graph to new records. After disconnection a −12 entry produced 38. Cold restart preserved 38 and undo restored 50. A later offline launch restored 50 again. An exported synthetic disk reimported byte-for-byte. The installed offline recognizer transcribed synthetic speech. No personal microphone or human trial is claimed.

The full browser exercise was on Boat with Playwright acting as the human operator. Local speech recognition there received synthetic English, transcribed “show a total of this column” and awaited submission. The model chose the previous carry plus the field. The guest displayed 1,450, discarded an interrupted draft, preserved the tape while adding an append subscription, accepted 730 offline, undid that append, applied a −200 refund, restarted and reached 1,560 on the next 310. The continuous recording includes the synthetic utterance mixed at the voice interval. The replay film uses archived choices and a new guest append. A separate boot with neither networking nor a Live channel restored the same committed result.

![Standalone guest after restart](results/standalone.png)

The engineering path works within the [four-function, 256-row limits](ARCHITECTURE.md). The signed-in RunPod integration provisioned the research GPU. The actual SSH bootstrap, authentication, score service, browser and Mac client were exercised. The command-line API-key provisioning path was tested with a simulated provider and failure cleanup. Unattended personal startup through an independent API key remains unverified. A network reset interrupted a control and required reconnecting. [Storage tests](STORAGE_RELIABILITY.md) passed, but the original v24 timeout remains unexplained. Backups are required for responsible use.

The [optional local pilot](LOCAL.md) was deferred. Two Apple Silicon checks reported elevated memory pressure and less than 4 GiB of potential headroom on the second check. The pinned 7B weight file alone is about 3.99 GiB. No quantized inference, comparative accuracy, access to live MLX logits, paired latency or CPU/GPU contention result is claimed.

## Frozen comparison

The [independent author](panel/README.md) supplied 24 fresh synthetic sessions with populated workspaces, 30 initial turns and four hidden cumulative probes per session. A simulated reviewer admitted drafts matching visible behavior. One scripted clarification was available per session. Success required cold restoration, offline execution and correct outcomes throughout the hidden sequence. Failed sessions remained in the denominator. The reviewer never changed a decision. A competent reviewer is a strong assumption. No guarantee of correct user-approved installations follows.

| Arm | First | Completed | Clarifications | Abstentions | Incorrect | Decisions |
|---|---:|---:|---:|---:|---:|---:|
| v25 | 19 | 21 | 5 | 3 | 0 | 262 |
| No context | 18 | 22 | 6 | 2 | 0 | 318 |
| No scoped edits | 8 | 10 | 16 | 14 | 0 | 562 |
| Fixed first option | 0 | 0 | 24 | 24 | 0 | 192 |
| Original v24 controller | 14 | 15 | 10 | 9 | 0 | 477 |
| Relabeled and reordered | 13 | 20 | 11 | 4 | 0 | 559 |
| Fresh service and checkout | 19 | 21 | 5 | 3 | 0 | 262 |

The 14B model used the same pinned weights and letter-logit scoring as v24. No training. The full controller solved 5/6 references, 6/6 events, 4/6 compositions and 6/6 multi-turn personal objectives. The 18 overall, 5 reference, 5 event and 4 composition thresholds passed. Five clarifications rescued two sessions. Three abstentions and zero incorrect admissions were observed on this panel. Every accepted event-only edit preserved the function ID, mode, seed, tape and checked lowering. The six successful synthetic personal sessions are unrelated to the five undisclosed objectives.

The v24 arm leaves its controller unchanged. A transport adapter exposes the first slot and maps its writes to the corresponding numerical ID. It has no way to choose a different function. The context ablation hides selection, recent events, pointer and conversational history but retains the typed directory. The scope ablation removes the specialized event, display and node edits while leaving formula creation and replacement. This removes capabilities, so its score cannot isolate the effect of better wording alone. Fixed-first-choice scoring has no neural information. The shuffled diagnostic changes actual handles and reverses the offered order together. Ablations are untrained greedy runs. No claim of statistical superiority is warranted.

Explicit context did not establish a benefit. The blind run solved the enlargement that the full controller interpreted twice as a no-op operand change. In the calendar failure, an all-row total was followed by comparison of a full YYYYMMDD to YYYYMM. The correct month projection was available. For conditional counting the first draft added the accumulator to itself instead of contributing one, then the clarification produced a predicate on the latest row. Conditional accumulation and both product objectives passed. The two-total difference was recomputed from per-row inputs. The guest can read another function's result, but this pass does not demonstrate learned dependency reuse.

## Historical regression

On the untouched twelve v24 scripts the new controller solved 5 initially and 8 overall versus 7 and 8 previously. This comparison retains the v24 machine-feedback retry and clarification protocol. The new controller gained S01, S02, S08 and S11. It lost S03 (extra and incorrect field labels), S07 (subtracted a negative literal), S09 and S10 (repeated left placement despite the rightward pointer). The first-request and safety regressions matter even though the totals matched.

S09 created two threshold comparisons and a third function computing surplus. The visible example returned zero, so the historical reviewer admitted it. The single-output driver invoked the first slot. On Stock 203 the first function returned 1 instead of 149. Both offline and cold probes detected this. This counts as **one incorrect persistent installation**. No post-hoc switch to the right card. The zero-wrong-install target fails across workloads. Require explicit output identity and avoid ambiguous multi-result commits in follow-up work.

## Latency

Times are milliseconds. Panel timers use a monotonic session clock on Boat, with the score service on RunPod over the private forward. The earlier v24 medians were 233 to first model decision, 510 to first guest mutation and 1,400 to draft completion on different tasks.

| Measurement | Median | p95 |
|---|---:|---:|
| Submission to first model choice | 319 | 371 |
| First choice to staged guest mutation | 698 | 831 |
| Submission to staged mutation | 966 | 1,163 |
| Completed attempt including rejection | 1,940 | 4,166 |
| Accepted one-action draft, 12 observations | 1,021 | 1,490 |
| Typed request to visible change, two completed typed turns | 1,018 | 1,231 |
| Mutation to presentation opportunity, three turns | 55 | 61 |
| Submission to usable visible preview, three turns | 1,231 | 2,014 |
| Release to transcription | 786 | 786 |
| Interrupt to acknowledgment | 13 | 13 |
| Interrupt to visible cancellation | 45 | 45 |
| Undo to visible restoration | 63 | 63 |

Browser measurements are from the live film and use two animation frames as a presentation proxy. Speech, cancellation and undo each have one observation, so their p95 is that single value. The typed median narrowly missed one second. The one-action edit and interruption met their respective two-second and 100 ms targets in this sample. Review and human confirmation time are excluded. The first guest mutation can be an incomplete expression.

## Private validation

Pending. No private prompts, recordings, ratings or feedback were used. Only Luca can assess whether at least three objectives work and whether the machine is useful. Use [the reserved mode](PERSONAL_TRIAL.md) after freeze.

## Reproducibility and cost

The combined handle and order perturbation solved the month case after clarification but lost two multi-turn objectives. First-request success dropped from 19 to 13. A fresh public checkout at f41fbec05ee83725d9cb919d3df1f077db201367 and a restarted service on the same A40 with cached weights reproduced 24 of 24 complete decision and action signatures. No cross-device inference claim. The clean CPU replay uses archived choices and rebuilt guests. It verifies all 168 case runs, plus the 12 historical committed paths. An interrupted unscoped run is archived separately and excluded.

One Secure A40, 65 GB ephemeral disk, pinned 14B bf16 weights. The session ran for about 30 minutes including preparation, the SSH interruption and fresh repeat. Estimated US$0.30 at the observed rate including storage, within the $1.20 engineering ceiling. At $0.60/hour the primary arm's 105 seconds correspond to about $0.018 of reserved GPU time including review and guest work. This is a wall-time allocation, not metered per-query billing. Boat used included credits only. The GPU was deleted after copying and verifying all essential traces. No paid resources were reserved for Luca.

[Reproduction instructions](README.md) · [Storage evidence](STORAGE_RELIABILITY.md) · [Receipt](https://github.com/ilbertt/reflex/releases/download/native-modality-v25-evidence/clean-checkout-verification.json)
