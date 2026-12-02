# Application corpus

The matched arms use 497 distinct verified images. Training includes all 353 verified training programs from the v1 original and expansion manifests. The new families contribute 144 executable programs across 23 authored algorithms. A given algorithm can have several input choices, sample lengths or parameter settings. Variants remain in the same split.

| Cohort | Programs | Content |
|---|---:|---|
| Train | 445 | 353 prior training programs, 48 signal meters, 28 memory routers, 16 sample scopes |
| Validation | 19 | Rising meter, unsigned maximum routing and weighted sample plots |
| Held-out programs | 19 | Minimum meter, XOR routing and pairwise product plots |
| Held-out families | 14 | 8 circular data recorders and 6 scrolling key-history applications |
| Held-out modifications | 12 | Independent single-word changes across four permitted fields and three values |

Signal meters maintain a persistent reading over time. Routers use an input to select one persistent memory cell and a second input to update it. Scopes draw adjacent-sample computations in the framebuffer. The family cohort tests recording and history operations unseen during v1 and v2 training. Template assignments were fixed in the corpus generator before model evaluation. The 52 evaluation programs represent nine algorithm groups, including the two directions of the history register. Outcomes for variants within each group can be correlated.

The offline builder assembles every new reference twice, once through the upstream assembler and once through the numerical ABI. An independent Python state-transition oracle scores both machine images on two ten-frame input traces. It compares all 65,536 arena bytes, 76,800 framebuffer bytes and the frame status after every transition. Both programs and oracle receive fresh host input words before every frame. Arbitrary initial pixels and arena bytes expose unintended writes. Each fresh task rejects an executable that presents an unchanged frame. In each new family, the scorer also rejects a valid, related sibling with a different required result. The public and held-back scoring tapes each yield 144 distinct reference signatures. A separate set of 132 scenarios/frames (11 initial reading levels and 12 frames per level) distinguishes all 144 fresh targets. Finite tests cannot establish program equivalence.

The [split manifest](manifest.json) records every task, executable digest and nearest training program by similarity of normalized instruction sequences. Normalization replaces immediate values, label names and register identifiers with typed placeholders. All 497 machine images differ. Each normalized shape belongs to one split. No fresh program repeats a v1 original, expansion, challenge or blind-audit prompt, normalized shape or executable. The median nearest-training similarity of the 52 evaluation rows is 0.900, and the maximum is 0.929. Shared ABI prologues, state loads and epilogues contribute to similarity. The familiar-family cohort tests transfer of related implementation components. Separate results for the two new families measure family transfer.

The [modification manifest](modifications.jsonl) is disjoint from program training and every v1 edit target. All 12 references execute through the actual SQLite/RCTL service on disposable applications. The checks compare the entire neighboring-word region, the observed revision and the intended write value. They use familiar request wording and new values of 6, 11 and 19. These changes test state personalization.

Run the following from the v2 directory using the v1 Python dependencies and built Rust encoder and bridge. The build re-executes all 144 new reference pairs and 12 new edit targets, checks negative controls, recomputes split audits and compares regenerated files byte for byte. The inherited 353 source rows retain their original v1 verification records.

```bash
python data/build.py --check
python -m pytest -q data/test_data.py
```
