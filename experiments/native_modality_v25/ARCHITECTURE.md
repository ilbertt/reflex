# A numerical workspace with a detachable model

An intention enters through a loopback browser. Speech is drafted locally with Vosk and awaits submission. The client also reports field and function selections and an optional pointed location. The session holds one outstanding draft, a generation and ordered numerical changes. It never interprets user text as executable code.

## Decision path

The pinned [v24 service](../native_modality_v24/service.py) scores the next alternative using Qwen2.5-Coder-14B-Instruct at aedcc2d42b622764e023cf882b6652e646b95671, bf16, SDPA and single-token letter logits. No training. The service tests prefix reuse at startup and retains a bounded cache across decisions. Only the two serving modules and a random session secret are sent over SSH at startup. The browser has no model or cloud credential. A shared secret authenticates the loopback score protocol inside a private SSH tunnel. The model service sees submitted requests, recent context, choices, schema and function summaries, including displayed results. Raw row arrays, local recordings and voice samples are excluded. Results and requests can themselves disclose record values.

[controller.py](controller.py) presents applicable actions and chooses among typed targets using the model. Names and strings come from selected lexical spans. Signed integer literals use the original occurrence and signed 32-bit checks. Fractions are refused. There are no intent keyword routes, textual code generators or domain-specific functions. A fixed grammar, standard column editor, labels and model instructions supply substantial structure. The model cannot arbitrarily manipulate memory or invent new UI primitives. Its responses are selections, with deterministic status and clarification messages.

[composition.py](composition.py) separates traversal, seed, carry update, guard, typed operands and per-row arithmetic. Comparisons consume values and conditionals consume a condition and two eagerly evaluated arms. An installed scalar can supply an operand. The alternative stack editor consumes and produces bounded intermediate values. The grammar provides reductions and mechanically emits a previous carry for an excluded row. Deciding to filter, choosing the comparison and its inputs, selecting the arithmetic and setting event policy remain model decisions. The guard can still be wrong.

## Admission

Each decision extends a speculative transaction over the dedicated COM2 channel. A proposal receives at most 64 choices, 14 top-level actions and 96 staged mutations. The runtime validates revisions, sequence, scope, shape, types and VM limits. It checks dependency cycles and referential integrity before publishing. Committing or deleting requires explicit preview approval. The runtime cannot decide whether a valid computation fulfills the human intention. Offline append, invocation, interruption, direct undo and cold restart use the guest without the score service. Undo is a single generation rollback and can include a data change. Unrelated or later changes require a backup.

[Guest and disk](guest/README.md) · [Function ABI](FUNCTION_REFERENCES.md) · [Timing and recovery](STORAGE_RELIABILITY.md)

## Product boundary

The local Mac hosts QEMU, input, display, connection management and opaque disk copies. The guest owns six columns, 256 records, four signed numerical functions and their policies. The 14B service does not boot inside Reflex. The standalone framebuffer can show committed state with no Live channel. Legacy COM1 remains available separately. No physical hardware was used.
