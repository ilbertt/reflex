# Independent v26 panel

Isolated sessions and a structural oracle. Do not import this package from a model, controller, or guest. `cases.a_cases()` and `cases.b_cases()` return JSON-serializable dicts with `id`, `public`, and `expected`. `judge.grade(case, observed)` is true only when `observed` matches that key and the checks below. It does not call v26 code.

Collect actual receipts after each turn and pass the final observation once
per case. At most one authored clarification per case, only if asked.
The judge never sees whether it was used. Expected state is the resolved state.
`python3 -m experiments.native_modality_v26.panel.check` verifies the canonical
case digest and checks the oracle on deliberately perturbed outputs.

The author had no controller files. The lead read the cases for feasibility
before implementing the runner. This is a fixed independent authoring and
scoring boundary, **not** designer blinding. Most A requests specify a
six-field schema; questions without one and actual mid-stream resource
changes require separate engineering probes. B measures actions on a
simulated resource state. A final list of effects alone cannot distinguish
the same action on the wrong event; verify each event prefix separately.

## Observed

A and B use different key sets. Extra keys, missing keys, bools, nulls, and coerced numbers fail. `type(x) is int` is required; `True` is not `1`. `0` is not `[]`, `""`, a missing key, or an omitted effect. `[]` is a real no-op, not `wait` and not `notify` of `0`.

A, exactly `fields`, `rows`, `fns`, `answers`:

- `fields`: `[]` if no table, otherwise six `{name, kind}` items in stated order. `kind` is `int` or `text`. Names are ASCII, 1–16, unique.
- `rows`: list of lists. Width matches `fields`. Text is ASCII, length 0–16. Integers are signed i32. `""` is empty text, not integer `0`.
- `fns`: zero to four `{name, form, args}`. `form` is `add`, `sub`, `mul` (two field names), or `neg`, `abs` (one). Order is definition order. A correction replaces the same name in place. A fifth function is refused, not swapped in.
- `answers`: append-only log, not prose. Tags: `cell` (`row`, `field`, `value`), `fn` (`name`, `row`, `value`), `count` (`of` = `fields` or `rows`, `value`), `kind` (`field`, `value`), `absent` (`row`), `refused` (`name`), `calc` (`value`). Unrelated talk adds nothing. Do not drop a logged `0`.

B, exactly `effects`, a list in event order. No `noop` op. Legal items:

- `{op: dispatch, handle: 201|202, value: i32}`
- `{op: suspend|resume|cancel, handle: 201|202}`
- `{op: notify, value: i32}`
- `{op: wait}`

`value` is required when the op has one, including when it is `0`. Handles are only 201 and 202.

## Public input

A `public.turns[]` has `text` and may have `clarification`. Sessions start blank: one table, signed i32 scalars, at most four pure functions. Coverage includes questions, one clarification, schema-only versus append-from-scratch, retrieve, unrelated turns, corrections, arithmetic, and reuse.

B `public` has `objective`, `initial`, and `events`. `initial` has `activity` (`busy` or `idle`), `capacity` (`0`, `1`, or `2`), `timer` (i32, `0` unarmed), `preference` (`201`, `202`, or `0`), and both workers. Each worker has `handle`, `status` (`ready`, `running`, `suspended`, `done`, `failed`), and integer `result`. Events are `{type: arrival, value: i32}` or `{type: timer}`. Pairs share events; intent or state differs, so effects differ. That includes an empty effect list, failed-worker handling, and competing objectives.

## Limits

The oracle checks structure, scalar recomputation, and the authored worker reading. It does not prove universal programs, speech, scheduling hardware, or a second clarification. Keep expected values out of the model prompt.
