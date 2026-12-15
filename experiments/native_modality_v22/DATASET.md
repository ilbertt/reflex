# A within-goal language and structure experiment

[Panel commitments](results/manifest.json) · [Training split](results/design.json) · [Fingerprints](results/train.sha) · [Representation survey](results/roundtrip.json)

## Authoring and judges

There are 64 computational goals in four equal cohorts and 32 paired changes of a behavioral requirement. The blind language author saw only the typed interface and independent behavior specifications. The steward produced the training-style and controlled wordings separately. The independent author wrote the natural request and a conversational request with irrelevant detail, 144 descriptions including guest requests. The steward checked the meanings manually. W2 and W3 share an author. The 16 development goals have the same test strength, but their phrasings were written by the steward. The [steward record](SEAL.md) and [language record](AUTHOR.md) describe their boundaries.

The four phrasing variants always use the same six public and 96 hidden cases. Every witness passed the conventional arithmetic interpreter, checked R16 and trace instrumentation, with original and relabeled bindings. The 9,000 cases across 88 goals include 638 overflows. The live eight have three initial confirmations plus six challenges and 96 hidden inputs each. The largest reference used 1,810 steps. These checks are finite. Neither tests nor human review prove utterance equivalence for all possible inputs.

## Training support

Boat restored the digest-pinned 100,000-program v21 archive. The steward blocked exact normalized graph identities, all evaluation phrasing hashes, matching stateful behavior signatures over the 16 v21 shared probes, four withheld C flow shapes and four new D family labels. Of the original programs 99,817 remained. The exclusion set also covered development and guest data. Identical behavior on the probe bank is sufficient to exclude a training item. Distinct responses cannot certify arbitrary semantic distinctions. The earlier corpus was generated from a restricted programming grammar. Different wording strings can still describe the same solution, and a topology does not uniquely determine a task.

| Selection | Programs | Control shapes | Dependency structures | Observed behaviors | Mean rows |
|---|---:|---:|---:|---:|---:|
| Main dispersed | 4,000 | 503 | 3,969 | 3,888 | 52.60 |
| Expanded dispersed | 16,000 | 503 | 15,541 | 15,033 | 51.35 |
| Extended | 64,000 | 503 | 59,278 | 55,958 | See [profile](results/expanded.json) |
| Concentrated | 4,000 | 3 | 3,918 | 3,887 | 43.27 |
| Left | 4,000 | 250 | 3,947 | 3,882 | 56.94 |
| Right | 4,000 | 251 | 3,946 | 3,889 | 57.21 |

Start with one example from every available topology and include those in the first 4,000. Shuffle that block and each of the next three blocks separately. The 16k and 64k conditions retain the smaller prefix. The concentrated arm selects high-frequency shapes. Its mix and mean program length also change. Do not interpret that contrast as a pure effect of diversity.

For a more tightly matched structural comparison, use eight A/B reference shapes shared by four goals each. Give each shape to just one arm. Pair 64 foreground programs per shape with alternatives from the same family outside the eight shapes, minimizing length-bin difference then opcode-count difference within a deterministic 64-item candidate window. Both arms share 3,488 examples. They have identical family counts, with normalized opcode total variation 0.002965. Exactly eight A and eight B goals are exposed per arm. C is withheld from both, so there is no within-C familiarity estimate. Analyze C and D separately. All 32 A/B goals stay in the paired comparison. An initial split underexposed B. This was corrected before the GPU pilots and the original split was never used for a scored dialogue.

No exact or normalized graph or wording overlap occurred in the 4k main, left or right subsets. The 16k and concentrated banks each matched one dependency skeleton after erasing constants. The goal itself remained excluded. Structural matches with familiar tasks are intentional. The [audit](audit.py) records these distinctions, including family and topology counts.

## Language conditions

The one-wording arm sees each item's original generator phrasing. The four-wording arm also samples a controlled substitution, an interface preamble and a conversational wrapper. The underlying action and conventional source targets do not change. The independent training-language supplement uses a second blind author to render mathematical requirement schemas for 1,545 items (214 scalar, 252 piecewise, 488 fold and 591 selective). Each relation was independently interpreted over all 16 cases and checked against the conventional source. These are independently authored templates rather than 1,545 individually drafted human descriptions. For other items the same controlled forms remain. The first conversion attempt misidentified the save behavior of a branch returning the old state. The fix checks both branches and the complete supplement passed before use. [Details](LANGUAGE.md)

## Representation choice

R1 and R2 each covered all 64 tasks and 6,528 case comparisons, all development and guest witnesses and 64,000 main-bank comparisons. The 2,865 host actions require 4,007 predicted fields in R1 and 3,563 in R2. Field entropy drops from 4.74 to 4.25 bits. Control fields drop from 838 to 394. The 1,769 producer ports remain explicit. Mean absolute producer index falls from 1.94 to 1.35 in the respective coordinate systems. This is a change in reference encoding. The actual dependency graph is identical. Both formats enforce the same validation, budget and behavioral criteria. Short development pilots tied at zero valid drafts, so the prespecified secondary criterion selected R2. Lower entropy alone cannot show transfer.
