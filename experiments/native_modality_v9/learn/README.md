# Pretrained numerical action adaptation

A frozen Qwen2.5-0.5B-Instruct transformer encodes the complete printable-ASCII input. A native projection predicts up to two triples of operation, target field and operand. Operations include installation/assignment, relative addition and subtraction, event binding, inspection and refusal. Operand pointers name exact typed objects, including references to pre-transaction fields. The primary numerical head can emit invalid combinations. The runtime validates them and retains the prior state on failure. Actuation, not a string or JSON parser, consumes the guest's output. The same source can run an optional ABI-grammar decoder.

## What was trained

The 237 support cases (219 different strings) and 103 dev cases (95 different strings) have disjoint wording. Twenty-seven conditional support cases supply both an inspection target and a state-conditioned completion, giving 264 observation/action examples. The final panel of 34 executions comprises two authors' requests in 17 groups, including the same conditional request with two different priors. Training wording was drafted before the model implementer saw the lead's final wording; the final strings and expected programs were excluded from fitting and selection. Case families such as assigning a deadline occur in several splits. This is generalization over related conditional actions and language, not an open-ended task distribution.

Every fit used the same pretrained checkpoint, ordered support, terminal checkpoint and seed-aligned batches. The nine fits used 320 AdamW updates each, batch size 32, rate 0.003. The closed arm predicts a training-vocabulary (type,value) pair and resolves it to an available candidate. The pointer arms score every candidate independently of its index, from its type, numerical/category metadata, and the LM vectors at and just beyond the mention. For implicitly available object handles, the network relies on the object's identity/type and learned sentence query. A shared ReLU readout sees the final, mean and maximum of 96 evenly sampled final-hidden coordinates, plus numerical state features when visible. The closed model has no copy mechanism for entirely unfamiliar literals.

The low-rank arm adds a genuine rank-four update to the final layer's feed-forward down-projection. It learns a 64×4 input projection and 4×96 output projection, restricted to 64 evenly sampled SwiGLU coordinates and 96 residual channels. The conditional additive residual is included **before** final RMS normalization; the RMS uses all 896 dimensions. This is algebraically a sparse rank-four modification to the 896×4,864 pretrained matrix. The implementation factors it at runtime, leaving the quantized model bytes immutable. It is not a full-rank fine-tune or LoRA on all layers. Its selected C export is 205,616 bytes including the downstream role and pointer readouts. Reconstruction does not require the independent test prompts.

## Frozen panel results

Here one-shot (1) is the initial generation; interactive (2) permits at most one more pass, after an actual requested INSPECT or a validator refusal other than model rejection. No hidden target or correctness label is available. The program can still install a plausible wrong policy. An equal-budget deterministic repeat without the observed state/receipt gives the initial stream again. The secondary grammar experiment restricts opcode/field/candidate combinations but cannot choose the requested meaning.

| Method | Dev one-shot per seed, /103 | Quantization-simulated host one-shot per seed, /34 | Host interactive per seed, /34 |
|---|---:|---:|---:|
| Closed operands | 27, 17, 24 | 1, 0, 5 | 3, 1, 4 |
| Typed pointers | 59, 54, 57 | 5, 6, 7 | 8, 10, 11 |
| Last FFN rank four plus pointers | 61, 57, 58 | 5, 6, 7 | 9, 10, 10 |

The dev rule selected low-rank seed 42. The pointer and low-rank arms each solved 18/102 immediate attempts and 29/102 two-pass attempts; the closed arm solved 6/102 and 8/102. The repeated seeds evaluate the same 34 cases. Setting only the fitted adapter delta to zero, while keeping its fitted numerical readout, changed 12/34, 12/34 and 15/34 initial streams by seed and yielded 6, 5 and 8 successes. These measurements do not show a reliable additional semantic gain from last-block LoRA. The simulation quantizes and dequantizes the input/weight rows inside Hugging Face's forward calculation. It approximates the deployed integer kernel.

All final C figures below use that deployed kernel and exported C head directly. On the same frozen seeds and requests, changing between original-precision hidden states and the selected C path left 17/34 initial streams identical. The float-state reference solved 6/34 one-shot, 10/34 interactive. The exact C path solved 5/34 and 8/34; one-shot quantization and kernel numerical differences lost two cases and gained one. Against the separate W8A8 Hugging Face simulation, 26/34 first streams agreed. Consequently exact-kernel and simulated counts should not be interchanged.

| Exact C weights and decoder | One-shot /34 | Two-pass /34 | Both phrasings one-shot /17 | Both phrasings two-pass /17 | Two-pass product under blank prior /4 |
|---|---:|---:|---:|---:|---:|
| Original head | 5 | 8 | 1 | 1 | 0 |
| ABI grammar, same head | 8 | 11 | 1 | 2 | 1 |

All gold operands were available for all 28 mutation cases. For the raw C head, the correct field and operand were selected together on 7/28 one-shot, 11/28 interactive. Overall field selection was correct on 12/34 and 15/34 respectively. The C grammar head improved compatible field/operand selection to 10/28 and 14/28. It produced 34/34 ABI-valid first responses, including deliberate declines. Nonetheless it incorrectly committed a mutation on 21/34 interactive cases. The raw arm did so on 17/34. Both models rejected the two missing-object wordings, but both committed an unwanted deadline on the two ambiguous wordings that supplied a duration. Type validity is insufficient as a deployment gate.

The C grammar image built the requested blank-state indexing preference plus 17 ms batching floor on one external phrasing; the other wording of that same goal failed. Across six event-containing requests it solved one completely. In the conditional Kimi case, the raw and constrained heads both inspected first and selected a different update for two installed class preferences. The corresponding lead phrasing failed. The raw C path used 17 second passes, corrected three errors and regressed zero successes; the grammar path used eight, corrected four and regressed one (a previously correct request for inspection). On the lead five-second case a refused initial response was corrected to SET deadline=5000. The independent alternative wording still failed. These are bounded state-dependent corrections and failures.

The oracle separately computes the target state, executes emitted actions using the common C transaction validator, and checks decisions for every combination of four workload classes, all seven events, and boundaries around both the intended and obtained pressure and temporal discontinuities. It compares eligibility, priority, retry and subsequent wake age. Distinct actions with equivalent observed behavior are accepted if the request's required commit/inspection/decline disposition also holds. Read-only and ambiguity goals specifically require matching that disposition. A secondary eight-case grammar QEMU study uses every fifth input and the last request, admits both successes and failures, re-executes real guest code, and compares numerical rows with the native CPU reference.

## Other baselines

The original v8 compact and TinyStories editors were evaluated on the same initialized prior graphs and natural-language requests. For blank compositions both v8 machine variants first use their compact constructor, as in v8 itself. Historical decisions were actually executed through the existing v7 numerical device across a matched boundary grid. The v8 algorithms lack the current explicit inspection and refusal operations; score differences across the full panel combine interface and intelligence. The compact path solved 2/34; TinyStories solved 0/34. A stricter post-hoc comparison keeps six initialized, single unconditional absolute edits of priority class, batch or deadline. On those six, v8 compact solved one and TinyStories zero; raw selected C solved zero immediately and one with feedback, and constrained C solved one and three. The evidence supports a small, fragile gain under the constrained two-pass configuration, not reliable ordinary-language control.

The additional textual baseline ran the frozen Qwen instruction model at its original precision with its native message wrapper. It received the full request, typed operand table and a short grammar; it had to generate a one/two-line textual update with integer operand indices. An isolated diagnostic parser decoded only syntactically complete outputs, never a partial answer. The method is zero-shot, whereas native readouts receive action supervision. Ten of 34 strings parsed. Two requests (both inspection wordings) met the complete behavior requirement. The guest has no parser, text projection, chat template or runtime dependency on this diagnostic harness.

## Reproduction

From the repository root, `L=experiments.native_modality_v9.learn` and `EV` names the restored learning evidence. Pass a new scratch directory to unpack/refit. The two compressed, non-pickle NumPy archives contain indexed subsets of true training/evaluation activations. They are used only for offline verification. Quantized archive inputs include 346 distinct strings/4,934 token positions; the original-precision archive includes the 32 distinct held strings/479 positions. Typed object extraction runs anew each replay. To regenerate from the pretrained source, use `learn.features` first on train/dev with default flags, next with `--held` into that same quantized directory, and then `--held --float` into a separate directory. On the reference Mac, six fixed source-checkpoint prompts at each precision reproduced the cached coordinates and energy exactly.

```bash
python -m "$L.cache" unpack --kind quant --archive "$EV/features-quant.npz" --cache "$TMP/q"
python -m "$L.cache" unpack --kind float --archive "$EV/features-float.npz" --cache "$TMP/f"
python -m "$L.study" replay --out "$EV" --features "$TMP/q" --float-features "$TMP/f"
python -m "$L.followup" --out "$EV" --features "$TMP/q" --replay
python -m "$L.refit" --features "$TMP/q" --reference "$EV"
python -m "$L.native_audit" --library "$LIB" --out "$EV" --dest "$EV" --replay
python -m "$L.comparison" --out "$EV" --replay
```

All nine refitted tensors sets and the selected guest binary head were reproduced on the reference host. For historical/program-text baseline reproduction use `baselines v8` or `baselines text` with `--replay`; these require separately restored older evidence or the Qwen source checkpoint. The text test and all teacher/reference operations remain offline.
