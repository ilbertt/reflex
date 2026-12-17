# Reflex 26 | The neural control unit

Design contract, not a results claim. The unit of observation is a **transition**:
what changed, which alternative won, and what the machine actually did. A plausible
sentence, a legal program, and an intended effect are three different things.

| Layer | Authority | Forbidden |
|---|---|---|
| A · deliberation | Qwen may answer, clarify, select a standing objective, or score the same alternatives as B. | Parsing generated prose as actions, instructions, receipts or grants. |
| B · control | Score a dynamic list of operations, then typed targets and values, including wait, stop, abstain or escalation. | A script selected by task ID, domain templates, inspecting oracle data. |
| C · execution | Validate handles, revision, request identity, permissions, arity, sequence and fuel. Run checked R16 and publish through the marked virtual disk. | Choosing an algorithm, fixing an incorrect but valid decision, inferring any intent. |

One session owns a guest. COM1 remains the historical console. COM2 carries
bounded little-endian integers. Input spans can be copied as data; a name
cannot become an instruction. Host clocks, wake delivery, scoring, consent,
microphone capture and browser projection are not resident guest intelligence.
The host may simulate resource availability, never a successful guest receipt.

## Authority over time

An objective retains its instruction, permitted effects and relevant objects,
not the next action. An incoming event is evidence, not a handler. Inference
can run outside the single writer lock. Bind a choice to an observation, current
owner, generation and outstanding draft. Recheck before dispatch; revoke before
cancelling transport. A reply from a former owner cannot finish a later turn.
Re-observe changed state instead of replaying writes. No polling of an unchanged
objective by a model. Human input outranks autonomous work.

Keep questions and immediate arithmetic independent of durable changes. Stage
schema and insertion separately and atomically admit confirmed edits. Bind
retries to the original base revision and operation identity, not text equality:
two intentional equal rows are allowed. A stale base never authorizes a new
append. Name explicit output handles; never select the first function by default.
An unset result is not zero. After disconnection the guest alone executes
admitted functions. A neural wake that needs the service cannot run then.

## Heritage

V6 and v7 distinguish worker execution from timer and dispatch policy. V8 and
v9 separate bounded protected execution from proposal and keep elapsed time
across changes. V14 pins dependencies and distinguishes a trial from admission.
V16 `kernel.inc` runs two independent jobs via `r16_run`, but `step_job16`
uses fixed relative weights. Reuse the VM, not that scheduler, as the neural
actuator. V23 demonstrates numerical program construction with a small resident
student, not general pretrained control. V24 supplies Qwen scoring. V25 supplies
the four-function graph, typed table, clock instrumentation and three-slot
storage path. Keep historical builds separate and use fresh disks.

## Other designs, not dependencies

* [Neural Random-Access Machines, v3](https://arxiv.org/abs/1511.06392v3),
  §§3–4: separate routing from primitive computation, include read/write and
  halting. Here addresses are exact typed handles, not learned distributions
  over a memory tape. Test relabeling and changed inputs rather than assuming
  a successful short trajectory implies generalization.
* [Neural Computers, v2](https://arxiv.org/abs/2604.06425v2), §§2–4:
  learned latent execution and frame prediction differ from Reflex's exact
  substrate. Test stability, reuse and controlled updates through guest state,
  not visual similarity. This is not a completely neural computer.
* [Skydive](https://openai.com/index/meet-skydive/), December 14, 2026:
  observation during work, user priority and review before consequential
  actions are relevant. Use guest deltas instead of streaming a desktop.
  No proprietary implementation or published speed ratio is assumed.
* [llm.asm](https://github.com/alesha-pro/llm.asm/tree/8871eed576d266baf1b8e36d630f6c94c694251c/06-zero-app-os/src),
  Alexey Fateev, MIT. `sandbox.asm` separates user execution, abort and timed
  return. `zapp_ai.asm:run_ai_pipeline` generates, extracts and repairs textual
  assembly; explicitly **not** our control path. No code copied.

See [Doppio](DOPPIO_ANALYSIS.md), [GS1](GS1_ANALYSIS.md) and
[preregistration](RESEARCH_PLAN.md).
