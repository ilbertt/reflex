# Independent v20 evaluation steward

This code belongs on the offline verifier. Exclude seal.py, test_seal.py and generated private materials from all training, proposal and selection environments. The deterministic oracle in oracle.py contains no tasks. The immutable seal is a digest commitment, not encryption. A future replay from the public source can verify the experiment but cannot establish a second blind evaluation on this panel.

## Protocol

On Boat, from the repository root with a C11 compiler available, run

```sh
python3 -m unittest -v experiments.native_modality_v20.test_seal
python3 -m experiments.native_modality_v20.seal "$SEALED"
```

Record the SHA-256 of manifest.json before final selection. The manifest commits to exact canonical JSON bytes, without a trailing newline. The command refuses to overwrite a file. Never infer a different task or edit the hidden panel from a model failure.

* Give blocked.json only to the data steward. The list excludes the digests of all final, guest, setup and calibration vectors from corpus construction. Never pass it to the models. The vector space is small enough to brute-force digests.
* Release calibration.json to the diagnostic team. These eight unscored tasks are distinct. A cohort label describes intended difficulty. Establish actual attainability by independent evaluation. Keep unsolved tasks.
* Release public.json only for frozen candidate generation. Its 48 records contain opaque identifiers, independently written requests and six public demonstrations each. No cohort, category hint, target vectors or hidden checks appear. Preserve state unless explicitly asked to save. Leave the input array unchanged.
* Keep private.json and witnesses.json offline until all methods have selected. The private file adds cohort, target and hidden checks. Every witness starts at the all-zero region vector except the last two guest changes, which start at their intended setup vectors. Each field action goes through the shared transactional API. Intermediate graphs, rows per block excluding function headers, lowered size and structured nesting depth (loop, optional break, optional guard) are recorded. These trajectories show a possible construction and make no minimality claim.
* Keep guest.json separately sealed until live acceptance. Send only the request and its three confirmed public examples. The last two dialogues each require a live setup, reboot and a change. A missing or incorrect predecessor precludes a successful correction. The offline witness never supplies that predecessor. Withhold scores until both guest arms finish.

After candidate selection, bind the E trajectories to the actual initial model output. Supply a JSON object mapping every public identifier to its first eight-word neural proposal. Run

```sh
python3 -m experiments.native_modality_v20.seal "$SEALED" "$STARTS"
```

The second invocation verifies the original seal contents and writes correction-witnesses.json separately. Its offline enumeration tests all 21 other single-field replacements, one scalar binary opcode change among ADD, SUB, MUL, LT, EQ, DIV, MOD, and every single compatible scalar or reference producer change (including edge arguments). Lowering rejects invalid changes. A strict structural failure requires a public failure, different canonical branch or call topology from the reference, and no tested one-edit solution. This is a finite neighborhood, excluding immediate changes, arbitrary new definitions and retargeting jumps. It cannot prove a global lower bound on repair size or exclude alternate solutions with different topology. The reference correction is an offline constructive witness, never a delivered fix.

## Judge contracts

All arithmetic is checked signed i32 after each selected primitive including intermediate accumulation, squaring, magnitude and subtraction. An overflow example stores a null result and requires R16 status 6 with unchanged state and input. Every ordinary example requires status zero and exact integer result, state and unchanged array. No public example traps. Public and hidden pairs are disjoint within each task. Other tasks can share raw boundary inputs. The held-out unit is a task, with all vector digests excluded from training and with complete control-flow shapes excluded for B through E. The topology audit reruns the frozen corpus design and checks actual canonical shapes against the training and development union.

For each of 64 records including calibration and setups the verifier checks 96 hidden examples. The first 39 exhaust arrays of lengths zero, one and two over minus one, zero and one crossed with the same three state values. Additional signed extremes, cancellation after overflow, zero and repeated runs, length 64 and seeded samples probe larger domains. This is exhaustive only on the stated cube. No full-domain symbolic proof is claimed.

The separate Python oracle supplies labels. Checked VM execution verifies the original, an equivalent subtract-negative-one induction update, and a relabeled graph with permuted identifiers. Independently compiled instrumented and ordinary VMs must agree on every result including fuel. The guest witnesses must finish within 4,096 steps. The test suite also exercises signed division overflow, unsigned byte bounds without truncation, recursive call exhaustion, nontermination, aliases and transactional rollback after a staged store. The tests explicitly distinguish an identity calculation from an apparently equivalent sequence that overflows before cancellation.
