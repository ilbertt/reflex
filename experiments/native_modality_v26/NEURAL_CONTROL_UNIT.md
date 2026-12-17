# Control cycle and evidence boundary

The controller's unit is a single scored choice, not a completion parsed
as an action. `decision.py` normalizes provider scores, optionally permutes
the list, and maps the returned position through a typed directory. Even
when there is only one possible operand the trace distinguishes that forced
selection from choosing among competing options. In hybrid mode a tie,
maximum probability below 0.65 or explicit handoff changes authority to
Qwen for the rest of the turn, on the same permitted alternatives. An
operand with value 95 is **not** an escalation.

`controller.py` projects columns, recent rows, temporary values, four
functions, objectives and worker state for each step. Word and integer
spans in human input are untrusted data. The model chooses a field name,
type, record destination, value, arithmetic operation and each argument
separately. For an expression, the model chooses the operator and its
children; the host emits postfix in depth-first order with explicit
function IDs and a final return. The lowering, seed default for last-row
mode, allocation of free IDs, fixed primitive descriptions and type filters
are manual. They do not choose a formula. Host menus expose a structural
prior: a record is filled in schema order and a binary operation takes a
left and a right operand. The hidden oracle must not supply either.

`transaction.py` binds the first mutation to the observed revision and
original ticket. The guest sees each staged packet and returns the new
draft. Only an explicit confirmation publishes a model proposal in the
interactive session. The human's row form submit, undo and invoke controls
are direct commands, not scored or subject to a second approval.
Panel auto-confirmation is a simulation, not human acceptance.
The session invalidates a turn before cancelling its model transport.
Event actions recheck the full guest view and both worker records.
At most 14 actions, 64 decisions, 96 draft packets and 90 seconds per
turn; the event path allows eight decisions. Deadlines are checked at
decision boundaries, not guaranteed kernel preemption.

`events.py` filters an incoming event against a persisted bit mask. No
selected effect follows from the mask. Only the scorer chooses whether
to dispatch, wait, notify, abstain, suspend, resume or cancel. In the
live session the host caps deliveries, supports a single-use wait and
offers synthetic resource/activity changes in the inspector. Worker
completion and failure are guest observations. The B simulator additionally
permits cleanup of a failed worker and input selection at dispatch; the real
guest initializes a worker with operands before granting its first quantum.
Events awaiting delivery and in-flight work are not durable.

The interactive client adds an opt-in temporary job path, outside the
registered A/B alternatives. Worker choice, operation, two operands, length
and subsequent grants are scored separately. A temporary proposal returns
directly to the human for approval. Validate the worker snapshot and
capacity immediately before acting. A replayed approval must not grant an
extra step. The session clears queued deliveries on interruption; changing
a subscription cannot inherit an event addressed to another objective.

`service.py` serves v24 numerical frames on one loopback port and an
optional, separately authenticated discussion socket on another. No score
request can carry an executable text result. Generated discussion is
display-only and is not a trusted statement of workspace fact. Prior
human utterances condition future choices but cannot grant consent.
Discussion replies are not fed back to the operational scorer. The live
client now scores a choice between no prior request and one of the last
four eligible human turns. Only the chosen turn can contribute additional
literal operands or enter the discussion request. Rejected, abandoned and
interrupted drafts are not added to that history. This filters conversation,
not the guest's saved table, and a model can still choose the wrong topic.
The frozen A–D runners and the guided film at `d309891` predate this change.
Free text
can still be wrong; UI labeling and the separate saved pane do not prove
the zero-false-claims gate. The inspector shows selected alternatives,
timing and validation, never model-private reasoning.
