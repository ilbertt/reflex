# Authority audit · synthetic trials

The public cases, native scores and hidden oracle are intentionally separate.
The scorer receives one observation, a question and candidate descriptions.
`evaluate.py` collects effects; `panel/judge.py` evaluates recorded outcomes.
The test author did not see controller code. The integrator did see the
synthetic cases. This is not a blind external benchmark.

| Trials | Decisions | Supplied information and mechanical constraints | Remaining semantic scaffolding |
|---|---|---|---|
| A01–A24 | Operation, field role and type, row, each value, read selector, operators and expression nodes, trigger, clarification, finish | Human spans, signed constants and distractors, guest column types, recent values, available graph outputs; max 6 fields, 4 functions. | Record values are requested in schema order. Fixed free IDs. Evaluation auto-confirms legal drafts and has separate answer categories. No initialized functions. |
| B01–B16, both sides | Effect, operand, input value and when to stop. Same primitive list generator, independent of case ID. | Visible event, standing goal, worker state, capacity and prior effects. No training examples or reference scheduler. Three effects and eight decisions per event. | Host simulator implements dispatch, suspension and cancellation rules. Capacity and typing change valid targets; masking still reveals legality. Explicit wait is observably different from no effect. |
| C · both preference orders and workload sizes | Grant to one of the eligible contexts or sleep. | Release time, category, cost, deadline, elapsed wait, available slot, preference and remaining work. | Generic host releases jobs, explicitly names deadlines and asks to avoid starvation; priority and aging are baselines, not neural operands. Zero capacity forces no grant. No inference during blackouts. |
| D · offset, magnitude, square and changed targets | Incremental steps, choice to acquire, graph structure and data dependencies. | One existing input field, unrelated sentinel, typed nodes, earlier requests and observations. | The host supplies the mathematical goal, serializes postfix, checks a draft on independent inputs, replays its exact bytes after success, and invokes on the chosen trigger. It cannot replace a rejected implementation. No installed solution at start. |
| Interactive fixture | Test selects each label. | UI, transport, permission and actual machine remain live. | Script supplies **all** intent. No neural credit. |
| Real timer pilot | Model chooses dispatch vs alternatives, then one of two targets. | Fixed additive jobs, a programmed standing instruction, timer deliveries. | The user already specified worker 202. This tests instruction routing and event-driven execution, not discovery of an allocation strategy. |

With the original, masked and shuffled arms, the independent judge requires
per-event ordering including the right worker and value. The relabeling
intervention changes the actual simulator worker keys, preference field,
human references and offered numerical operands together, with an inverse
map only at scoring. The pair 201/202 becomes 317/909 to preserve ordinal
requests. Candidate-order permutation is a separate intervention. None
of these controls makes the evaluation free of model priors or task framing.
