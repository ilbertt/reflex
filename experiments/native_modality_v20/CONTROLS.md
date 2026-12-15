# Offline textual and historical controls

Run the following on Boat, using Python and a C11 compiler from the repository root.

```sh
python3 -m unittest -v experiments.native_modality_v20.test_score_controls
python3 -m experiments.native_modality_v20.score_controls "$PUBLIC" "$INPUTS" "$SELECTED"
```

Record the printed SHA-256 digest of controls.json before scoring. Preserve that file and the original inputs. After every arm has selected, verify the panel digests against the sealed manifest and run

```sh
python3 -m experiments.native_modality_v20.score_controls "$PUBLIC" "$INPUTS" "$SELECTED" "$PRIVATE" "$OUT"
```

Use public.json and private.json for the final evaluation. For calibration the same unsealed calibration.json can fill both positions. Keep its artifacts in separate folders. The selector only consumes the public projection. Every supplied arm must cover the entire input panel. Missing files skip arms. Both output files are exclusive creates. The second call requires identical input bytes and identical public replay before reading private labels.

## Inputs and comparison

* stock.json, adapted.json, coder.json and strong.json are arrays of records with id and text (an ordered array of strings). The restricted diagnostic interpreter checks answers without running the proposed code in Python. V19 interpreter outcomes are separate retrospective diagnostics. In particular the newer judge supports early loop control and checks intermediate summation overflow. Unsupported signatures, contract failures and unsupported execution are recorded separately from wrong outputs. Neither interpreter establishes equivalence beyond the tests.
* pointer.json and combined.json contain the original v19 rollout form with id and candidates. Each candidate contains numerical actions. A missing predicted stop, excess length or invalid lowering is a failed attempt.
* history.json contains only v19 training records with id, request and actions. Where split is present, only train is used. Retrieval takes up to 64 distinct nearest graphs in the v19 lexical order. The deterministic arm takes the nearest followed by up to 63 v19 single edits of that one graph. The composition arm uses the historical chain routine with up to four proposals. These are bounded adaptations of the earlier controls. They do not share the region generator or receive its ranking scores.

Select the first all-public survivor in supplied order. A failure ends checking of that candidate. An invalid numerical graph gets zero executions and an unsupported text proposal is charged for its first attempted case. Native calls have 50,000 VM steps and text has 50,000 interpreter charges. Recorded counts include proposals after the first success for coverage only. Hidden tests are needed only for public survivors. The strongest retrospective rank cannot displace the public selection. Rank is one-based, with 65 indicating no discovery in the capped 64-proposal list. Native and text proposal counts can differ. These controls do not establish matched wall time or computational cost.

The output has metrics by arm and cohort including all, rows by arm and id, and hashes of the selection file and private panel. For a full panel BC and ABCDE aggregates are included. A wrong selection passed public but failed hidden. An abstention had no public survivor. Coverage counts tasks where any proposal passed both sets. Parser and execution counts refer to candidates. The v19 judge pairs count task-level changes under that interpreter's own first-survivor rule on the same proposal order. They are separate from v19 model scores on the new judge.
