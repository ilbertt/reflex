# Generating a workspace computation

The pretrained Qwen model and the compact v8 encoder each receive the complete request and emit a sequence of native numerical symbols. Inputs, previous results, signed literal pointers, arithmetic instructions, comparisons, native selection and a reference to an existing object all have numerical symbols. The decoder maps a postfix stack to backward SSA references. For example, emitting the two input symbols followed by MUL causes the decoder to construct two input nodes and a multiply instruction referring to them. The program table, operation order, constants, comparison direction and returned computation come from model outputs. The arithmetic engine owns validation, isolation and checked integer arithmetic.

The primary study has 176 training requests (165 distinct strings), 48 distinct dev requests and 32 independent requests grouped into 16 pairs. A second author supplied a further eight-case transfer check after freezing the primary fits. Distinguish the three genuinely held whole-program shapes from familiar intentions with unfamiliar wording. The support includes calculator construction, offset and affine transforms, addition of retained state, ordinary folds, conditional contribution, calling a previous object, and deliberately unspecified requests. It excludes the full scaled or squared gated folds and absolute difference evaluated as held one-shot programs. The test-source authorship is recorded with each request.

## Architecture and selection

Qwen uses the exact v9 W8A8 encoder, taking the last, mean and maximum of 96 bounded, evenly spaced coordinates from the final token states. The compact model uses the 1,154-dimensional request features from the original v7 typed-42 language pipeline ported in v8; this contains lexical features and trained neural features. Both readouts combine their original input vector, a normalized rectified 128-dimensional seeded projection and a bias. Ridge regression fits independent categorical logits at 17 output sites. Nine trailing sites have a single possible symbol because no support program requires them. The representation can build a finite range of graph structures. No stored program is selected from a phrase-to-application table.

An exact-value symbol selects the ordinal position among explicit integer input objects from the existing typed bank. A separately learned symbol can negate an observed signed value; this permits the word “minus” to occur as an operator or part of a number. The bank includes zero as a static numerical anchor. It does not interpret “triple” as an explicit integer candidate. All required nonzero direct-copy operands were available on 10/12 literal-bearing independent requests. That diagnostic concerns the direct-copy interface: a more capable program generator could synthesize the same behavior using arithmetic. The independent panel's “triple” phrasings were retained.

The primary fits use seeds 42, 91 and 137. Validation-only selection picked seed 42 for all three model arms. All nine fits were replayed and reproduced their output tensors. Features were regenerated from the real models on all 213 unique support/dev inputs, 32 independent inputs, and 18 auxiliary inputs. The guest never consumes the offline feature bundles. The selected C decoders matched all 768 support, dev and held numerical output streams of the primary models. Maximum primary confidence difference was 1.44e-6.

| Source and decoder | Support, out of 176 | Dev, out of 48 | Independent, out of 32 | Both phrasings correct, out of 16 |
|---|---:|---:|---:|---:|
| Qwen raw numerical output | 176 / 176 / 176 | 2 / 2 / 2 | 1 / 1 / 1 | 0 / 0 / 0 |
| Compact raw numerical output | 176 / 176 / 176 | 7 / 7 / 7 | 1 / 2 / 4 | 0 / 0 / 0 |
| Verified Qwen-to-compact distillation | 176 / 176 / 176 | 7 / 7 / 7 | 1 / 2 / 4 | 0 / 0 / 0 |
| Stock Qwen, offline textual computation | — | — | 5 | 1 |

The selected raw foundation model's only independent success was an appropriate abstention. Of its other outputs, 20 failed stack construction, two were mechanically ill-typed and nine were valid but implemented a wrong nonempty function. The selected compact model produced 14 stack failures, two ill-typed outputs and 15 wrong nonempty installations. It succeeded on a request to invoke an earlier operation and offset its result. Both selected models solved 10/10 familiar requests expressed with previously unused numerical values. Syntactic agreement and input-value transport are substantially easier here than interpreting new words.

The textual diagnostic used the original-precision instruction model with its chat wrapper, a fixed list of variables and arithmetic operations, greedy generation and a 64-token cap. Its expression parser exists solely in the offline experiment. It executes a strict AST subset through the checked numerical oracle and never evaluates Python source. Of 32 attempts, 22 constructed a valid bounded expression. Both wordings of absolute difference were solved. Neither system solved a complete unseen scaled or squared gated fold from an independent natural-language request in the primary one-shot task. The numerical head had task-specific supervision while the textual control was zero-shot. The comparison combines adaptation, representation, inference precision and decoding differences.

## Training-time specialization and example feedback

Distillation generated every teaching program from the seeded Qwen fit, then accepted only programs passing the training oracle. All 176 were accepted at each seed, so the compact student received the same output labels as direct supervision. Its identical selected 827,232-byte projection demonstrates successful transmission of this bounded support and no measured independent generalization benefit from distillation. In a separate single-threaded M3 CPU run, 1,755 input tokens required 15.382 s of cumulative Qwen model feature extraction. Numerical prediction took 12.0 ms, 9,472 independent truth and fold checks took 20.7 ms, compact encoding took 25.8 ms, and fitting/serializing the student took 17.0 ms. These are one-time specialization costs on this host. The released Qwen projection uses 224,496 bytes, in addition to the much larger backbone.

A registered secondary control penalized differences between equivalent training-view readouts. Its validation rule retained the original weights for both model sizes. A width-32, type-aware grammar beam improved the selected compact top candidate from 1/32 to 4/32, with 1/16 equivalence groups both correct. Among its top five proposals 9/32 requests had a fully correct program. Giving an offline selector one externally labelled numerical example lifted accuracy to 7/32, and three examples lifted it to 8/32. The compact arm passed 3/8 separate independent transfer prompts without examples, 4/8 with three. Corresponding Qwen counts were 1/32 without examples, 3/32 with examples, and 0/8 then 1/8 on the separate wording panel. Labelled demonstrations disclose the desired computation at supplied input points; this is additional supervision. A fixed-score rerun without those labels cannot make the same correction. No selection used test targets. Neither the grammar nor the paired-view objective supplied a new class of general-purpose understanding.

The five candidate ranks from the selected portable C grammar beam matched the independent reference for 2,740 candidates on 548 requests across the two arms. Lower-rank ties were sensitive to floating-point reductions. The beam reference explicitly accumulates FP32 dot products in the same order as the portable implementation. An oracle that supplied the correct structure, retaining predicted immediates at position-compatible slots, recovered 6/7 applicable selected Qwen cases and 11/12 applicable selected compact cases. Correcting immediate values alone recovered 1/7 and 2/12. Those denominators are small and include programs without variable literals. Additional leaf/operator/edge substitutions on equal-length programs are recorded in the diagnostic file.

## Composition with an independently installed callee

A distinct Qwen native head learned to link prior objects using the same full-prompt features, numerical symbols and decoder. Each support example used a pure addition, subtraction or affine callee; no training callee filtered values. For example, a caller that squares a saved object's output emits two CALLs with the supplied x and y, MUL on the two returned values, and ADD to its accumulator. The caller deliberately has no knowledge of the saved object's formula. Ordinary standalone distractors tested whether it could choose not to call.

Each seed solved 80/80 support and 6/22 validation requests. Each solved 12/12 supported-form and 3/12 independently worded whole caller–callee tests. These are four prompts under three novel filter callees, rather than twelve independent wordings. The one independent request understood under all three gates was “Pass the measurements through slot zero and tally the amount it gives back for each one.” The externally worded square, scale and saved-result requests failed. The complete effective scaled/squared gated computations were absent during training even though the supported caller form was present. A positive linked demonstration therefore establishes modular computational reuse under this specific interface. It cannot be counted as one-shot success on the six primary unseen composition requests. The external caller protocol, all trial records, reproduction code and guest demonstrations distinguish the two tasks. [Link protocol](LINK.md)

The selected caller binary has 204,428 bytes. The fast host and guest use `v10_decode(3,...)` with `V10_LINK_HEAD` enabled. All 126 numerical streams from its selected C output projection matched the three-way host evaluation, including the 24 held pairs. A repeated source pass regenerated its 107 distinct feature vectors exactly.

## Replay

From the repository root, `L=experiments.native_modality_v10.learn` and `EV` names the restored learning evidence folder. The numerical learning checks below need the reference NumPy, safetensors, Torch and host compiler. All stored feature tables are typed non-pickle arrays and are used only for offline verification.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m "$L.study" replay --out "$EV" --support "$EV/support-features.npz" \
  --held "$EV/held.json" --held-features "$EV/held-features.npz"
python -m "$L.secondary" replay --out "$EV" --support "$EV/support-features.npz" \
  --held "$EV/held.json" --held-features "$EV/held-features.npz" --extra-features "$EV/secondary-features.npz"
python -m "$L.native_audit" --root "$EV" --held "$EV/held.json" --out /tmp/v10-native-audit.json
python -m "$L.beam_audit" --root "$EV" --out /tmp/v10-beam-audit.json
python -m "$L.diagnostics" --root "$EV" --check
python -m "$L.link" replay --out "$EV/link" --features "$EV/link/features.npz" \
  --requests experiments/native_modality_v10/bench/linked.txt
python -m "$L.link_audit" --root "$EV" --check
```

The `study`, `secondary` and `link` replay modes perform new fits, compare every coefficient with the released arrays, reissue the native stream, and check the recorded semantic verdict. To regenerate features from the frozen pretrained sources, use `features --lib "$V9_NATIVE_LIB" --base "$V7_TYPED_42" --out "$EV/support-features.npz" --verify-existing`. Add `--extra "$EV/held.json"`, `--extra "$EV/secondary-panel.json"` or `--extra "$EV/link/input.json.gz"` and the corresponding `--out` path to verify the other pools. `text_baseline --source "$QWEN" --held "$EV/held.json" --out "$EV/text.json.gz" --verify` repeats real greedy diagnostic generation at original precision. The deployed ELF contains none of those teacher programs, expressions, output labels or corpus caches.

### Repeating the linked-object test inside the guest

Three independent boots started with all four slots empty. Each guest received the plain-language filter request at slot 0 using the foundation model, then eight fresh caller requests at slot 1 using the learned caller head. All three generated callees passed 33 scalar probes. Across the 24 caller/installed-callee cases, 18 caller proposals installed, 15 met the requested behavior, and all 24 numerical streams and functional verdicts matched the native CPU predictions. Correctness was 12/12 for supported wording and 3/12 for independent wording. All 504 scalar/fold probes preserved the neural forward count. The runtime retained the previous revision and last result across six rejected changes and retained the last result across eight checked overflows.

```bash
python3 -S -m experiments.native_modality_v10.learn.link_guest \
  --image "$IMAGE" --data "$EV/link" --out "$TMP/link-guest" --jobs 3
cmp "$TMP/link-guest/guest-summary.json" "$EV/link/guest-summary.json"
```

The check stores every fresh emitted row, install receipt, invocation reply, result revision and last value. The arithmetic oracle independently computes the requested value from the actual scalar or collection inputs. An additional oracle executes the model's actual installed rows, including the accepted but incorrect scaled caller, so faithfulness and requested correctness remain separate.
