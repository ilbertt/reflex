# Reflex v14 — What the machine gained from prior use

**The experienced guest solved four of six new compositions and three of six later stateful transfers. The same guided search starting empty solved none of either.** The effect was descriptive on six sequences. Three successful compositions actually called both retained leaves. One came from the compact model directly. The new operand representation improved several historical ranking tests, but alone it solved three of 48 primary trials versus four for the v13 representation.

## Discovery versus selection

The experiment froze eight goals, two independently written phrasings per goal, three paired model seeds and six acquisition sequences before fitting. Every method started with the same three prerequisite acquisitions on each discovery trial. All arms used the compact path, including prerequisite setup. This removed foundation-prefill time as a confound and limits conclusions to the compact controller and the two search heads. A deterministic treatment has one trial per request. Each learned treatment has three. The comparison unit for the paired tests is the goal. [Frozen design](study/PROTOCOL.md) · [Guidance design](guidance/PROTOCOL.md)

The table gives results for the 4,096-execution condition. The separate 20-second condition produced the same correct, wrong and abstention counts. Both conditions allowed three answers, 16 initial proposals and 32 further admissions, and every timed trial ran in a separate guest. Setup costs are recorded separately. All target counts in this table also passed the full prerequisite criterion.

| Method | Correct / all | Wrong | Abstained | Precision on installs | Correct option initially → eventually | Questions | Protected executions |
|---|---:|---:|---:|---:|---:|---:|---:|
| A · deterministic | 2/16 | 6 | 8 | 25.0% | 0 → 2 | 36 | 35,838 |
| B · v13 features, refit | 4/48 | 8 | 36 | 33.3% | 3 → 4 | 79 | 67,146 |
| C · operand-aware | 3/48 | 1 | 44 | 75.0% | 3 → 3 | 74 | 67,764 |
| D · operand-aware and compositional | 18/48 | 1 | 29 | 94.7% | 2 → 20 | 112 | 82,516 |

The primary C–B difference was −1/48, with an adjusted paired p-value of 1.0. C abstained on all 24 alternate-wording trials. D solved 8/24 first wordings and 10/24 alternate wordings. Its extra coverage cost more searches and more answers. Eleven correct D selections used two acquired objects, six came from other compositional proposals and one came from the mutation search. The learned head prioritizes eligible objects and typed wiring. A deterministic grammar supplies the wires, parameter placements and arithmetic combinations. The study cannot attribute the full D–C gain to the neural scorer.

With perfect hindsight, the union of admitted programs covered 6/16, 7/16 and 7/16 requests across the three seed indices. The last two unions cover B–D only. That diagnostic combines work from several runs and supplies no deployable answer. Candidate availability remains the main limitation. [Machine-readable measurements](results/metrics.json)

## What the encoder changed

The two 2,977-parameter networks share the same historical data, optimizer, 80 epochs, 122 inputs, 24 hidden units and seeds 13, 37 and 73. Both were fitted on 3,491 training rows and evaluated on 1,401 historical development rows. The new 49-feature graph slice propagates X, Y, ACC, LAST and literal provenance through ordered typed input ports and summarizes producer/consumer edges, output shape, reuse and depth. The guide sees the proposed numerical graph. It has no access to the hidden function. Object eligibility and dependency revalidation use stored metadata. The encoder has no feature for the callee's full body or proof.

Across matched seeds, historical edge selection rose from 48.9% to 72.8% and dependency selection from 50.0% to 77.1%, with ties counting half. Operand reversals rose from 42.2% to 48.8%. Across 6,390 changed slot permutations per seed, the operand-aware representation and score stayed identical. Within 31,343 unequal-utility historical pairs the old feature collision count was nine and the new count zero. The new scorer's historical within-request ranking scores were 59.7%, 45.3% and 43.0%. The variability and fresh-task performance argue against a general improvement in computational discovery. The separate host readout matched all 1,824 scored alternatives from 458 live queues. [Diagnostics and limitations](guidance/README.md)

## Learning through retained computations

Each sequence acquired two constituents, requested a parameterized operation, repeated it, attempted a constituent edit, requested a different stateful calculation, and restored the workspace in a new QEMU process. The primary longitudinal comparison pairs guided composition with guided fresh search. Both used the same six goals, seed, controller and per-request caps. The other four arms help isolate how much deterministic wiring contributes.

| Memory condition | Later tasks / 6 | Stateful transfers / 6 | Wrong later installs | Later replies | Later executions |
|---|---:|---:|---:|---:|---:|
| Fresh deterministic | 0 | 0 | 1 | 10 | 9,126 |
| Exact cache | 0 | 0 | 1 | 10 | 9,126 |
| Verified retrieval | 0 | 0 | 0 | 12 | 11,692 |
| Deterministic hierarchy | 1 | 2 | 0 | 17 | 14,457 |
| Fresh guided | 0 | 0 | 0 | 8 | 6,395 |
| Guided hierarchy | 4 | 3 | 0 | 17 | 9,973 |

The guided hierarchy solved parcel, mileage, stock and quota calculations. It used both verified leaves for parcel, stock and quota. Mileage came directly from compact proposals. Three incompatible edits were rejected, preserving the original dependencies. After the other edits, the guest solved the mileage, energy and supply transfers using live calls to both leaves. None of the later or transfer goals was already present in the relevant live workspace. Requiring all prerequisites and any necessary edit to succeed reduces guided performance to **3/6 later and 2/6 transfer**. All 16 earlier correct results still available for retest passed. The primary difference was four additional correct later computations, exact paired p = 0.125 and Holm-adjusted p = 0.5. More sequences are needed to estimate the general effect.

Experience did not reduce initial effort. Guided composition spent 17 replies against eight for fresh search. Repeating the six requests required six replies and two compact forwards in aggregate. The four confirmed hits each reused with zero clarification. The two unresolved requests account for the remaining work. Across the six workspaces, compiled object bytes increased from 1,415 after initial compositions to 2,074 after transfer. Each guided workspace preserved its own data, object revisions and evidence. Restart checks exercised 152 probes of 19 retained objects in this arm.

### Leakage and proof scope

The historical screen compared all 20 exact reference functions to pre-v14 training, development and prior targets, generated graphs, installed programs and stored notebook objects, including both v13 fits. Every comparison had a distinguishing numerical input. This excludes identical functions within that inventory. Erasing literal values yields older structural matches for all six first compositions and one transfer. The historical action-training filter withheld 104 overlapping graph fingerprints alongside v13's original exclusions. This design tests acquisition with new bindings, and tests five transfers with unseen parameterized trees. It cannot exclude general concepts in pretraining. [Audit implementation](audit/history.py)

Offline Z3 checks used checked signed 32-bit intermediates and concrete retained callee state. In the execution condition all four successful guided later computations and one of three successful transfers were proven equivalent for a single invocation over the four inputs. Two transfer comparisons remained inconclusive. The finite verifier also checked long sequences and actual CPU invocations. These results leave user intent, future edits and physical execution outside the proof. [Proof implementation](audit/certify.py)

## Usable workspace

The runtime now stores four tables of up to 64 rows. Each row has three typed integer columns. The user selects two projected columns and binds executable slots to a cell. Inference constructs the arithmetic and the linked graph. The user supplies examples, selects the data and confirms a change. The guest handles iteration, subscription delivery, checked execution, evidence and versioning. The two demonstrations were recorded after exploratory development. They are separate from the frozen benchmark.

**Expenses.** A synthetic transaction table stored signed hundredths, a day number and a binary category key. Generated product and accumulator functions selected reimbursable amounts. A confirmation that omitted a refund was rejected. The corrected total was 1,050. An append changed it to 1,475. The user changed the rule, undid the edit, retained a gross and a selected report, and attempted an incompatible dependency replacement. The guest rejected it while preserving both reports. After a cold boot, new rows produced 3,299 gross and 1,625 reimbursable. The session used seven numerical questions, four compact generation passes and ten cell invocations. The binary key in this example is explicitly supplied by the operator.

**Inventory.** A different column order supplied receipts and dispatches to a generated subtraction and accumulator. A shipment changed 26 units to 19. An atomic backfill brought it to 24. A new shipment after restoration returned 19. Three numerical questions, two compact passes and five cell invocations were recorded. Both sessions used zero external inference, and the post-restore actions used no new neural generation. The guest scans the bounded collection on each event. This is a small explicit-save workspace, with one rollback version per object or cell.

Each 22,604-byte snapshot contains records, typed numerical graphs and confirmation metadata. The guest checks the envelope, reconstructs callable objects in dependency order, compiles new executable pages and replays constraints. The host relays opaque bytes. The two production demonstrations each passed in both direct and UEFI boots. Sixty-four additional installed reducer calls took a median 7.57 µs and no inference. A profiling assertion initially used the total after the first post-restore append; the isolated profile uses the saved pre-append total of 2,450. The production image and study configuration stayed fixed.

The linked footprint was 520,991,072 bytes, including 507,985,804 shared model bytes. The guest passed 129 fixture checks and 57 production checks, including inherited workspace and protection tests. The numerical-path audit checked fixed human input, row encoding and snapshot transport. No dedicated physical machine was authorized. PIC/PIT compatibility, COM1 and physical cold-boot transport remain hardware tests. [First-boot checklist](HARDWARE.md) · [Interactive instructions](machine/README.md)

## Next experiment

Freeze a larger family of multi-stage workflows and compare learned ordering with deterministic ordering over exactly the same verified objects and routes. Add a held-out test in which only the callee’s verified properties distinguish the useful object. That directly tests the current representation’s missing information while keeping the observed memory benefit measurable.

## Reproduction and infrastructure

The two complete regimes covered 392 benchmark sessions, 1,712 transactions and 72 additional restart boots. Boat independently replayed 26,346,646 hidden numerical observations and 11,808 protected guest probes. The isolated wall monitor sampled at most one QEMU process. Neither regime had an overrun or a flagged clock discrepancy. The runtime protected and rechecked dependencies before accepting a change. The earlier and new rankers were fitted together on Boat with NumPy 2.5.5 and SafeTensors 0.8.0. Ubuntu 24.04 clang, LLVM and LLD 18.1.3, mtools 4.0.43 and the pinned Limine loader produced the media. Inference used the self-contained CPU guest on an eight-vCPU secure RunPod instance. Six execution shards were followed by serial timed runs. The first 14 minutes cost approximately $0.055 in CPU time plus temporary disk, against $2.054883 available at entry. Boat was covered by the existing allowance. The verification receipt records final usage and replay status. [Reproduction commands](study/REPLAY.md) · [Delegation ledger](DELEGATION.md)
