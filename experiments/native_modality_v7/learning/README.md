# What the lifecycle readouts learned

The selected adapter installed correct policies for all 32 withheld class/gate/event compositions and all 32 unfamiliar numeric requests written in training-language constructions. It passed 1 of 32 independently worded initial-panel requests and 2 of 32 independently worded replacements. The output was valid for all 128. The selected model applied the wrong behavior even with correct values on three requests. It passed both canonical live policies and failed both independent live policies.

| Arm | Validation per seed (72) | Test per seed (128), in seed order 42 / 91 / 137 |
|---|---|---|
| Direct native | 72 / 72 / 72 | 57 / 61 / 57 |
| Typed native | 72 / 72 / 72 | 67 / 73 / 76 |
| Assembly | 72 / 72 / 72 | 57 / 61 / 57 |

The selected seed was 42 under the registered tie rule. On independently worded initial and replacement cases together, its direct closed-literal counterpart beat it 25/64 to 3/64. On unseen numeric values their scores were 0/32 and 32/32. A closed output vocabulary cannot express unseen integers in this control. Each assembly control spells integer literals as individual lexical tokens too. Together these results favor exact numeric transport under known wording and expose unreliable interpretation of roles under paraphrase. No frozen v6 scheduler can emit the new fourth wake result with its original three-return codec.

## Model and experiment boundary

The study reuses the sentence, token and convolution weights of the validation-selected v6 scheduler typed-42, SHA-256 `5869ff2060a035f034c7b74684ef62e8f3ac9ea670639ccf4aa546f5f1fb95aa`. That scheduler was pretrained on Reflex scheduling requests. It is a small task-specific language encoder. The frozen weights plus the original hashed language features and observed revision feed a nonlinear seed-dependent ReLU projection and regularized linear categorical readouts. Seeds independently initialize projections and fit their output weights, with identical data and a shared pretrained encoder. Fixed ridge fits have a single checkpoint. Training uses 720 requests, validation uses 72, and the original test uses four groups of 32. Sentences within the independent panel recombine two separately authored clause families. They are templated research fixtures.

Training provides complete graph and operand supervision. In the fixed-shape teacher, every example has 21 SSA nodes, five bindings and one four-value save. Most positions always have one label. The exported codec stores that label as a categorical head with one possible output. The inference path can reproduce this scaffold regardless of wording. No claim of discovering the graph structure follows from this panel. Every single-valued and varying cell is enumerated in each exported `codec.json`; positions are zero-based, with five cells per native packet.

| Arm | Total categorical cells | Constant cells | Varying cell indices |
|---|---:|---:|---|
| Direct native | 145 | 137 | 1, 12, 22, 27, 42, 57, 131, 136 |
| Typed native | 145 | 140 | 12, 22, 27, 131, 136 |
| Assembly | 124 | 116 | 1, 9, 18, 22, 35, 49, 117, 120 |

The native arms produce signed integer packet cells directly. The assembly arm emits lexical tokens, joins them into lines and parses them. With a fixed topology its eight informative categorical targets are isomorphic to direct native; their tied scores follow from the construction. Typed training replaces positions for maximum age and batch age with a learned selector over numerical mentions, chooses whether to copy the resource threshold or emit zero, and binds event identities and observed revision through fixed typed codecs. Locale-independent decimal tokenization normalizes seconds to milliseconds. The three pointer heads receive auxiliary labels from the offline teacher at the three supervised operand sites. Those sites and type channels are inductive biases supplied by the experiment. No teacher, policy template matcher or assembly parser is called during native generation. The secondary temporal study adds generic unit and relative magnitude information to the pointer fit. All arms use the same frozen language backbone, examples and seed-specific primary random features. The typed arm's auxiliary weights and pointer projection change its parameter count and data supervision; raw adapter sizes and timing are in `fit.json`.

Each primary semantics result covers 980 actual-device decisions per request, crossing seven event kinds, four job classes including a fourth class held out as a preferred label, seven boundary ages and five pressure observations. The fourth class is exercised as ordinary work. The never-retry result is constant for every training law. The comparator evaluates the installed device against an independent predicate, records all receipts, and leaves the prior policy installed if replacement fails. `score.decisions.table` stores distinct [expected4,observed4] vectors concatenated as eight scalar fields. Base64-decode `score.decisions.indices` to obtain the table entry for every observation in `study.probes` order, including all failed decisions. The observation count is measured per request. Real job completions, worker failure recovery, blocking and OS timings are evaluated in the separate runtime evidence.

## What fails under paraphrase

For the selected model's two independent live requests, the batch and maximum age switch roles. The model also selects the CPU-time field in place of other outstanding interactive work. On the initial request it dispatches the background job at age 20 ms while interactive work is outstanding. The reference keeps it deferred until age 80 ms. On the independent edit it also retains the old preferred class. Inference supplied with canonical wording generates the intended edits on the same numeric ABI.

Replacing all three numeric operands with teacher values increased primary independent wording/replacement success from 3/64 to 46/64. Replacing the preferred class and gating field as well reached 64/64. Replacing event subscriptions alone stayed at 3/64. This is diagnostic oracle assistance. The unassisted count remains 3/64.

The secondary pointer comparison uses the same primary graph readouts, changes only fit-time scalar ranges, and then adds relative-value and unit features. On 48 fresh independent requests per seed, the original and range-only fits each score 34 / 29 / 5. The relation-enriched fits score 34 / 33 / 5. These additional features have a small, seed-dependent effect on this second language panel. Very different exact rates between independent panels show sensitivity to their phrasing.

In the separately registered single-seed graph control, a preferred class can bypass both gate and batch, bypass only batch, or obey both; deadline override applies to everyone. These three graph sizes, operators and dependencies differ. On 24 matched-language cases, direct native, typed native and matched assembly achieved 17, 17 and 24 complete successes, respectively. On 24 unfamiliar-language cases, they achieved 3, 0 and 4. All three identified the exact underlying graph topology on 7/24 unfamiliar cases. Structural identification alone can still assign an incorrect field, literal or event. The subset is too small to rank architectures in general.

## Using the evidence

Set `LEARN` to the hydrated v7 learning evidence directory and `V6BASE` to the hydrated v6 `scheduler/typed-42` directory. From the repository root, replay all exported predictions and executable-device results with the project Python environment.

```bash
python -m experiments.native_modality_v7.learning.study replay --out "$LEARN"
python -m experiments.native_modality_v7.learning.temporal replay --out "$LEARN"
python -m experiments.native_modality_v7.learning.shape replay --out "$LEARN"
```

Generate a fresh policy from one of the exported readouts in Python. `prompt` is the human request and `revision` is the observed device revision.

```python
from experiments.native_modality_v7.learning.model import load_emitter

generate = load_emitter(learning_evidence / "typed-42")
packets, diagnostics = generate(prompt, revision)
```

Fresh CPU fits can be run into a new directory. Limit BLAS threads for consistent timing on an otherwise idle machine. We used two threads on the Mac. Wall time is hardware dependent.

```bash
python -m experiments.native_modality_v7.learning.study fit --out "$NEW" --base "$V6BASE"
python -m experiments.native_modality_v7.learning.study teacher --out "$NEW"
python -m experiments.native_modality_v7.learning.study evaluate --out "$NEW"
python -m experiments.native_modality_v7.learning.temporal fit --out "$NEW"
python -m experiments.native_modality_v7.learning.temporal evaluate --out "$NEW"
python -m experiments.native_modality_v7.learning.shape fit --out "$NEW" --base "$V6BASE"
python -m experiments.native_modality_v7.learning.shape evaluate --out "$NEW"
```

The archive holds all 12 full fit exports, six supplemental pointer coefficient files, generated actions and failure records, raw case corpora, typed live pairs, selection and aggregate summaries. The sole canonical demonstration checkpoint was chosen before reviewing transfer receipts. Nine primary per-fit validation/test files distinguish generation costs from worker CPU consumption. The study consumed zero RunPod GPU hours.
