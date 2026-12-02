# Fresh v3 program corpus

The generator and frozen manifest cover 182 requests and 179 distinct executable images. All constants, channel bindings, implementation variants and paraphrases of each update-law template stay in one split. The common frame contract specifies observable inputs, legal writes and display output. The encoder receives only the natural-language prompt.

| Split/cohort | Requests | Independent update-law groups |
|---|---:|---:|
| Training | 142 | 17 |
| Validation | 16 | 5 |
| Test, familiar-family programs | 6 | 2 |
| Test, composition | 3 | 1 |
| Test, paired paraphrases | 3 | 1 shared with familiar |
| Test, long scans | 4 | 1 |
| Test, unfamiliar families | 8 | 2 |

Training teaches delayed-sample displays, scalar raster filters, and key-gated indexed memory banks. The composition test asks a bank to update its selected cell with a difference relative to a remembered reading and refresh that reading independently of its key gate. The long scan requires conditional accumulation, a running count, per-position painting and two saved result words. The unfamiliar families are a two-threshold alarm and a four-bin histogram. Their reference programs require hysteresis state or a clear/scan/display loop sequence. The repeat streak family provides an independent validation novelty. Three human-worded descriptions of distance displays pair with test programs. Report them separately because they share three reference images with the familiar cohort. All 24 test requests represent six independent update-law groups.

Every reference is linked from native identifiers and assembled separately with the textual encoder. The Python oracle computes expected state transitions directly from the requested law. Two 12-frame tapes compare all arena and framebuffer bytes, plus frame status. They use randomized initial memory and framebuffer contents, numeric boundary cases, key transitions and repeated input levels. A blank program and a legal program with a misdirected framebuffer store must fail for every request. Additional tests distinguish all 179 different observable implementations on the actual public, hidden and independently seeded tapes and reject plausible wrong-sibling programs. Finite execution checks cannot prove equivalence.

The builder checks for exact image and normalized instruction-structure collisions against the v1 source, expansion, challenge and blind sets, the v2 primary corpus and its extra composition set. Cross-split collisions are rejected. The manifest includes each evaluation task’s nearest normalized training instruction sequence. Shared prologues, common family loops and similar operations produce near neighbors. The long validation and long test templates share scanning and rendering mechanisms and use different predicates and update laws.

From the repository root, hydrate the prior data and build the ABI and v1 bridge as described in the v2 reproduction instructions. With the verified Python environment active, run these commands inside tmux:

```bash
python experiments/native_modality_v3/corpus/build.py --check --out experiments/native_modality_v3/corpus/fresh.jsonl
python -m pytest -q experiments/native_modality_v3/corpus/test_bench.py
```

The generated JSONL is ignored by Git. Its SHA-256 and ordered task manifest are in [manifest.json](manifest.json). Reconstruction consumes no model weights, training results or network resources once the prior corpora and dependencies are available.
