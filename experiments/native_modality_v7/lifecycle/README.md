# Host lifecycle and measurement

A queue holds at most 64 admitted jobs, each carrying an explicit completion deadline and a finite v6 buffer program. Two prestarted, unprivileged v6 executables block inside the operating system reading separate private input pipes. A commit installs a validated score graph atomically. An eligible, highest-ranked candidate receives a slot, then the host writes that candidate's binary work packet to the pipe. After a successful or failed operation, that one-shot process exits. Its replacement occupies the slot and blocks in a fresh read. Worker identity persists across a policy edit for already-running work.

The scheduler thread blocks in a selector until a notification or the earliest armed monotonic deadline. The source thread sends arrivals on a socketpair. An active-only watchdog checks an executing child's CPU, elapsed time and RSS every 2 ms and signals its completion or failure through the same mailbox. Sleepers have no monitoring thread and consume no routine inference. The scheduler records a separate capacity event after completion. For a finite buffered arrival burst, several posted notices can share one selector return. The OS supplies kernel scheduling, pipe suspension, clocks and process isolation. A registered timeout uses the OS selector's timed wait. This is a soft real-time mechanism.

### Numerical interface

The existing v6 BEGIN, ADD, BIND, COMMIT, DISCOVER and ABORT retain their identifiers. In the host v7 device, SAVE takes four SSA handles with types boolean, integer, boolean and integer. They return eligibility, rank, one-retry permission and the job-relative wake age in whole milliseconds. A negative wake age withdraws the candidate's timer. The valid arm range is 0–60,000 ms and a past request is refused. When the target was future in the sampled observation but elapsed during evaluation, one immediate expiry preserves the requested transition. Each event evaluation may replace the timer. The progress bound requires a learned rule to return a future wake age or a subscribed external event to arrive. Ties resolve by actual submission time and then job ID. A rule can legally starve work. A commit invalidates previous timer generations while preserving every queue entry, completed output and currently owned process.

Fields 1–9 and the seven event kinds keep the v6 definitions. Field 10 counts other outstanding class-1 jobs, queued plus active; field 11 is the declared workload cost. Unknown live resource measurements use -1. The fixed catalog maps event k to (100+k,k,k). The ordinary host numerical score path and the binary boot guest are independently verified implementations.

| Host control | Arguments | Successful return after status 0 |
| --- | --- | --- |
| 16 CLOCK | none | monotonic ns |
| 17 WAIT | maximum ms | mailbox readiness, monotonic ns; wakes on the earlier armed timer |
| 18 ARM | job, installed revision, absolute job age ms | absolute monotonic ns, revision, generation |
| 19 DISARM | job, token generation | empty |
| 20 INSPECT | job | state, submission/start/finish ns, completion deadline ms, live timer token |
| 21 CANCEL | job | empty; cancels a queued job or requests termination of its active capability |
| 22 POLICY | zero or SSA index | revision, node and event counts, subscribed events, return handles for zero; otherwise the node's numeric tuple |
| 23 SLEEP | running job | empty; SIGSTOP with observed stopped status |
| 24 WAKE | suspended job | empty; SIGCONT for the same owned worker |

The learned study programs control pipe release, dispatch, retry and timer registration through their four numerical returns. Direct suspension and continuation of in-flight work are verified controls available to the controller. An explicit test sees operating-system state T, resumes the same process, and verifies its checksum. A 1 MiB submission held stopped consumes its wall limit even with an undrained pipe. The child enforces the original v6 bounded work and output format. Invalid actions, fields, quota excesses, cancellation and stale generations have distinct receipts.

### Timing interpretation

The raw record includes intended external arrival, actual source post, scheduler receipt, timer target, observed expiry, dispatch handoff, completion returned to the scheduler and verified output digest. The dispatch time denotes the parent handing a task to its pipe writer. The first CPU instruction following kernel wake was not instrumented. Wake notification latency is post-to-observation, timer lateness is expiry-target-to-observation, completion latency is actual post-to-available result (including collection and slot replacement). CPU time comprises process CPU for the host and separate wait4 receipts for the child; child CPU includes executable startup. Reported RSS is the maximum individual worker peak. Idle wake counts exclude the mandatory end-of-window sample. Idle CPU and wake counts are proxies. Energy was not measured.

The paired arms share the same bounded worker and workload. The polling comparators collect events only on their 2 or 20 ms ticks. The recorded v6 comparator receives ordinary external notifications and a 5 ms fallback tick because it lacks a wake-age return. The hand-written personalized arm and generated arm use the same event source and one-shot timer path. Frozen input streams remove inference from paired timings. Both live demos re-run inference at install and again during an edit. Five short patterns on one Mac support descriptive medians; the host was not reserved and these measurements do not establish population-level performance differences.

The source of the live workload includes bounded XOR, image subsampling and FNV64 buffer programs. A directed deadline case keeps a real interactive FNV64 computation running in one slot long enough to cross the 80 ms bound in the other. The workload's 1 ms hard completion target is intentionally impossible and is scored as a miss. For the long all-zero input, modular exponentiation independently computes its checksum.

Run `python -m experiments.native_modality_v7.lifecycle.benchmark --help` for fresh matrix measurement and archived-record replay. Pass the original v6 legacy JSON with `--legacy` to replay its numerical decisions as well. Run `python -m experiments.native_modality_v7.lifecycle.demo --help` for live or replayed generation and `python -m experiments.native_modality_v7.lifecycle.probe --help` for the directed deadline and failure evidence. Running `python -m unittest experiments.native_modality_v7.lifecycle.test_lifecycle` exercises the mechanism independently of trained parameters.
