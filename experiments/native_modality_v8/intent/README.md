# V8 intent interpretation

The exact v7 port is the standalone baseline. A separately trained constructor retains the same dimensions, numerical ABI, graph family and learned input pipeline. An input transform additionally recognizes single English cardinals zero through nineteen when immediately followed by an explicit time or size unit. Both matched new arms use that transform. The model still selects which values populate which operands. The graph-aware editor retains the original v7 parameters. [Preregistered comparison](PROTOCOL.md) · [Replacement crossover](CROSSOVER.md)

## Data and fitting

We used 360 distinct training laws with two views each, 36 distinct validation laws with two views each, and 36 further distinct test laws with three views each. New test values prevent exact full-law overlap. Eighteen test laws recombine three preferred-class, gate and additional-event triples withheld during fitting. Each test law has a reordered request, a different request with a distractor number, and an independently phrased complete replacement. These 108 requests recombine investigator-authored clause families. Six further requests on three disjoint laws were written independently via tools-disabled Kimi and used only after selection. Cases include integer milliseconds, fractional seconds and number words. The grouped denominator of 36 measures whether a law is solved across all three formulations. Conditions, maxima, event subscriptions and required words are specified in the released corpus and source.

Both new arms use the v7 signed numerical action vocabulary. A semantic readout scores resource-limit, batch-age and cutoff roles for individual quantity mentions. During training, four supervised lexical prototypes distinguish each role and distractors. The prototypes and their negative directions replace eight columns of the original 272-dimensional quantity projection. The remaining projection, encoder and whole-program random features come from the corresponding v7 fit. A ridge readout learns the output symbols and a second ridge readout learns the three quantity scores. In the paired arm, an additional squared-error term encourages equivalent requests and same-role mention pairs to produce similar output scores. The control builds the identical design matrices and sets that term's weight to zero. Both arms use a single full-batch solve for each readout, the same support, coefficient counts and regularization. The original seed-specific v7 exports are historical baselines. All six new exports reproduced every tensor in a second local fit. The selected constructor occupies 4,430,876 bytes as an inference safetensors export.

Training labels identify the roles and operands in a fixed graph family. The 21-node graph scaffold and categorical singleton columns inherited from v7 limit conclusions about program structure. Explicit unit conversion does not determine the intended comparison, gate, preferred class or event set. The optional normalization supports the stated English cardinal and unit vocabulary. The C and Python implementations agreed on 522 inputs plus exact-size buffer checks.

## Measured generalization

Each exact case requires a valid transaction, correct subscription set and agreement with an independent predicate on all 980 scheduling decisions. Every candidate stream is executed through the real v7 lifecycle device. Values describe seed 42, 91 and 137 in that order. Each seed sees the same requests, so pooled counts characterize repeated fits and cannot be treated as independent people or independent laws.

| Constructor | Exact primary requests out of 108 | Exact externally authored requests out of six |
|---|---:|---:|
| Original v7 typed | 7 / 1 / 22 | 1 / 2 / 2 |
| Original v7 plus lexical normalization | 9 / 2 / 27 | 1 / 2 / 2 |
| New supervised control | 12 / 10 / 18 | 3 / 1 / 2 |
| New paired-invariance arm | 40 / 6 / 19 | 2 / 0 / 2 |

All six new fits solved all 72 familiar-language validation requests. The preregistered tie rule selected paired seed 42. The paired arm's pooled primary score was 65/324 against 40/324 for the matched control and 30/324 for raw v7. Seed 91 regressed in the matched comparison. The pooled external scores were 4/18, 6/18 and 5/18 respectively. None of the twelve fitted-model/input-mode combinations solved even one of the 36 held laws under all three requests. The six-request external set and three related wording families give limited coverage.

For the selected fit, all required values were present in its bank in 108/108 cases, versus 79/108 for raw v7. It still chose the correct complete set of constants only 40 times. The priority class was correct on 105, the gate field on 104, the event set on 90, the threshold slot on 63, the batch age on 68 and the maximum age on 72. Its performance by test view was 12/36, 28/36 and 0/36. It solved 19/54 familiar-triple and 21/54 withheld-triple requests. The main improvement is concentrated in some wordings and seeds.

## Five seconds versus 20 milliseconds

The independent v7 regression mentions a 20 ms batching floor and a five-second maximum. The original digit-only numerical bank contains only 20. Both model slots then select 20. Patching just the generated deadline to 5000 restored complete behavior. Replacing just the spoken-word spelling with `5 seconds` exposed both 20 and 5000 and the unmodified v7 readout solved the whole request. An isolated host intervention held the original sentence features fixed while supplying the normalized bank: all 980 decisions passed. Conversely, normalized sentence features with the original bank still produced a 20 ms maximum. This locates the v7 failure at availability of the time quantity for this request. The unit conversion is correct once the digit is present.

The selected v8 readout bound both amounts correctly in this case but chose an incorrect event subscription. Correcting only those subscriptions restored complete semantics. This is a separate error which a time-value check or isolated successful timer observation would miss.

## Replacement, partial edits and ambiguity

The selected model failed all 36 third-view replacement laws whether the replacement phrase was present or absent and whether the input revision was zero or one. Replacing all three numerical operand values restored 18/36; correcting all six supervised roles restored 36/36. For v7 plus normalization the corresponding count was 30/36 after the three numerical substitutions. The 0/36 primary replacement outcome therefore includes substantial lexical/role errors beyond the revision flag. In a separate bounded partial-edit probe with two different existing graphs, the frozen graph-aware editor solved 8/12 applications and the selected whole-program constructor solved 0/12. Full-replacement and local-edit devices have different supervision and access to prior state.

All three ambiguous requests without explicit quantities were rejected by the selected constructor. It committed on all three additional underspecified requests containing a number. The normalized v7 baseline committed on two of those three. No single gold policy was assigned to these requests. A rejected unresolved pointer is insufficient evidence of ambiguity detection.

## Reproduction and evidence

Run from the repository root with the documented NumPy, PyTorch and safetensors environment. Set `V7` to restored v7 evidence and `OUT` to restored v8 intent evidence. To refit, use fresh output storage with the first two commands below. The replay commands regenerate each numerical packet and independently execute the decisions.

```bash
pkg=experiments.native_modality_v8.intent
python -m "$pkg.study" fit --v7 "$V7" --out "$NEW"
python -m "$pkg.study" evaluate --v7 "$V7" --out "$NEW"
python -m "$pkg.study" replay --v7 "$V7" --out "$OUT"
python -m "$pkg.crossover" --v7 "$V7" --out "$OUT" --replay
python -m "$pkg.guest_panel" --v7 "$V7" --out "$OUT" --replay
python -m "$pkg.check_quantities"
```

The archive contains all six inference exports, codecs and fit statistics, grouped training/validation/test data, independent Kimi wording, every model and baseline generation, structured oracle traces, regression interventions, ambiguous and partial-edit records. `guest-panel.json.gz` contains 115 host reference cases, the expected prompt revision, both models' numerical packets and semantic verdicts. This file is available to the verifier only. The standalone image consumes model tensors; human text is the sole inference input on its serial terminal.
