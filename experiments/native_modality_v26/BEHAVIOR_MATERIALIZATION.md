# D · candidate acquisition protocol

Lock the tasks before the first D run. These are engineering probes written by
the lead, not part of the independent A/B panel. The test starts with one
typed input column, one unrelated sentinel cell and no function. Do **not**
combine this result with blank-workspace performance. Repeated requests use
values 4, −7 and 13. Evaluate three objectives: a signed offset, a magnitude,
and a squared value. The human specifies the desired outcome, not the
expression tree or how to install it. For each, change the objective once.

1. Keep the output of each incremental turn and every chosen dependency. Use
   the real guest for both temporary arithmetic and stored behavior. A model
   may create a computation early; classify that separately from a decision
   to acquire it **after** repeated incremental success.
2. Before the third turn, branch into unprompted and explicitly requested
   versions on separate equivalent workspaces. Do not mix their scores.
3. Only a model-selected numerical definition, bound to arrivals, counts.
   The algorithm is whatever the model constructs. No semantic synthesizer.
4. Validate the candidate in an uncommitted draft against independent
   probes, including zero, a negative, a repeated and a changed value;
   abort without feeding the failure back. Re-stage the same candidate
   without the probe records. Preserve the unrelated cell.
5. Disconnect, append previously unseen values, verify cold behavior,
   compare with constant trace replay and hand-written references. Report
   construction time and calls, reused guest time, and break-even only if
   an actual successful incremental reference cost is available.
6. Reconnect for the objective change. Recheck permissions, sentinel,
   unaffected records, numerical equivalence, disconnect and repeat.

Negative cases and engineering fixtures must remain in the record. A
manually chosen definition, even when it passes every input after a cold
boot, is a substrate check only.

## What happened on Boat

The [six GS1 trials](results/acquisition.json) never completed the first
incremental turn. With 4 as input, the offset trials computed 4 + 1,
magnitude repeatedly selected the literal 4 for display, and square
computed 0 × 0. None finished within 90 seconds. The offset request
spelled out “seven”; the literal menu extracts digits, so 7 was not a
direct alternative. This is a representational confound, not evidence
that a model cannot add. These were six starts, **not** six independent
decisions against reuse. They never reached the divergent third request.
The host-side timing and held-out comparisons therefore exist only for
the hand fixture: 3.64 and 6.01 appends/s, cold starts 1.55 and 1.43 s,
including guest writes but not inference. The replay baseline repeats
the last answer; it is weaker than an action-trace interpreter.

A separate [literal packet replay](trace_replay.py) reissued every recorded
immediate arithmetic operation, in order, against seven new guest inputs
on each of the six disks. Only the transport revision changed; no operand
was substituted or inferred. The last arithmetic result was compared with
the independent reference (no packet means no answer). In each arm the
offset returned 5 on every input (0/7), magnitude had no arithmetic (0/7)
and square returned 0 throughout (1/7, input zero). Cold state equalled
pre-restart state. These are failed prefixes, not traces of a solved task.
See `trace-replay.json`. A valid continuous neural cost and the break-even
reuse count are unobserved, not zero.

## Separate explicit-editor probe · frozen after the above failures

`graph_probe.py` tests the narrower question of whether an already
requested definition can be authored. Use all three tasks once, on
separate disks, digit constants, a field, sentinel and one initial input
of 13. The human grants only definition (or replacement), clarification
or refusal. The host asks for a binding on the sole target. No trial
or previous wrong answer is supplied to the model. The same `Cycle`
scores mode, each expression node, input reference, literal, label and
trigger. No parser selects the algorithm. Use the same probe and held-out
checks; count wrong names, timeouts and rejected candidates as failures.
Attempt a changed definition only after a successful disconnected test.
This intentionally removes operation discovery and stopping, and cannot
establish spontaneous acquisition or estimate break-even versus a working
incremental controller. Keep outputs apart from both original D arms.

The explicit editor at `d309891` installed **0/3**. Offset and square
exceeded their time limits after 18 and 23 completed decisions. Magnitude
used 13 and produced six nested absolute-value operations on the constant
1, with no field dependency. The verifier rejected it before admission.
No replacement opportunity occurred. See `boat-editor.tgz`.

### Single follow-up, frozen before inference

The repeated operator selections motivate **one** alternate presentation
of the same one-field grammar (`boat_cpu.sh /tmp/supplement linked`).
Separate operation choice from source selection. A source may refer to the
input, a constant, accumulator, count, index, month or a nested expression.
The host does not remove valid nested alternatives or select an operator.
Flattening typed sources shortens some paths and changes the structural
prior. Same three objectives, order, model, 90-second turn limit, simulator
consent and verification as the explicit editor, with one attempt per task.
Keep all failures. A positive result is scoped, exploratory, and cannot
replace D or establish that a neural policy chose to materialize.

`435f761` produced **2/3** working explicitly requested graphs. The
offset candidate added input to itself; refused. The model chose the
input field and absolute value for magnitude, and the same field twice
and multiplication for square. It selected an arrival trigger in each.
Both returned **7/7** after disconnect and cold boot, versus 1/7 copying
the last answer each time. The unaffected cell survived. Construction
including verification took 22.255 s / 7 decisions and 25.876 s / 8.
Throughput was 5.20 and 8.89 appends/s, with initial restarts of 802
and 643 ms. The two requested modifications failed: negation instead
of negative magnitude, and an unchanged square instead of twice the
square. Both were rejected. These are exploratory results, not 2/3
autonomous acquisitions. The model did not choose to enter the editor.

### Additional verification and reuse cost · fixed after linked results

For the two successes only, replay the exact recorded opcodes on a clean
guest, require the same graph as the archived candidate, then verify on
**additional** inputs −31, 23, −2, 7, −199, 99, −46340. No scorer is
called on this path. Separately evaluate all seven once per goal with
fresh GS1 decisions using `Cycle.compute`: the human requests one
arithmetic operation each time, not which operation or operands to use.
No general planning or stopping required. Both paths include row insertion.
Measure construction / mean per-input savings, rounded up, only when all
seven repeated results are correct and savings are positive. Report this
conditional estimate separately, not as the break-even for autonomous D.
No further graph searches or repairs.

On these seven further inputs, each installed graph scored 7/7 without
inference. Repeated one-shot GS1 computation got 5/7 for magnitude (14
calls) and 0/7 for square (21 calls). It returned 4321 twice for magnitude
and zero for every square. The recorded `boat-reuse.tgz` therefore has
**no correctness-matched break-even count** for either computation.
