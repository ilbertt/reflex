# Storage controller study

The compact model uses a 96-unit recurrent decoder and a learned projection of request features. Inputs include signed-independent counts of hashed words, adjacent word pairs and character trigrams. A native step predicts up to three integer fields. Its first head chooses the command, and two conditional heads emit its operands. The runtime receives these integers directly. The four discovered reusable blocks have request-local handles. The CALL head scores each discovered block's numerical signature and body, with tied weights across slots. A missing helper remains missing.

The matched assembly arm generates lexical command names, operation names, integer spellings and newlines one token at a time. Its text parser produces the same storage packets. Each model gets at most 96 packets. Assembly has an additional ceiling of 480 lexical steps. The runtime enforces its own execution and resource limits independently. Reported generation latency includes numerical observation processing, storage actions, and synchronous singleton decoding. The decoder pass count excludes the once-per-request context encoding. These rates measure bounded virtual storage.

| Arm | Training targets | Runtime input |
|---|---|---|
| direct | Native packets | Request |
| progressive | First third assembly, remainder native | Request |
| assembly | Lexical assembly | Request |
| memory | Native packets using previously generated blocks | Request and numerical object discovery |
| interactive | Native packets, inspections, draft probes and correction trajectories | Request and execution receipts |
| interactive_memory | Native packets with feedback and discovered blocks | Request, receipts and object discovery |

All arms train the same initialized network architecture. The language representation has no pretrained weights. The progressive arm shares recurrent and request parameters across its two output modalities. The standalone safetensors export contains the entire compact fitted policy, including its output heads. Learned helper selection, the numerical ABI, storage type checks, the event dispatcher, and the independent filesystem oracle have distinct implementations.

For each seed the sampler visits the same synthetic request IDs across arms. Every policy case occupies two equally sized sampling slots. Feedback arms use an execution-verified correction trajectory in one slot. Other arms use the clean trajectory in both. All arms receive the same auxiliary helper-construction requests. The offline teacher deliberately substitutes a stale SAVE revision, records the actual refusal, and then trains the correct retry. The fitted policy emits its own probes, handles and retries. The feedback-masked test supplies zero status features at every step and retains explicit object discovery. The fault test introduces one stale SAVE revision at evaluation and records both the generated and executed packets.

Before each panel, the fitted model generates four reusable objects from separate support requests on empty devices. Exact agreement of the resulting executable object store with its support specification determines acceptance. Only accepted generated objects enter the primary memory bank. Import relocates each object to a layout-specific slot. The reference-bank diagnostic supplies the four offline teacher objects. The oracle-selection diagnostic substitutes a reference handle only when a model already emits CALL and there is a corresponding reference CALL in ordinal order. It does not insert a missing operation.

The final checkpoint at update 600 is selected independently of all test scores. Additional family-support controls replace date-law training outputs with type-law outputs in the same sampler positions and retain their layout seeds. All component scores include data and metadata preservation, exact directories, every file's path and future arrivals after restarting the store.

## Reproduction

From the repository root, fit and evaluate a single compact controller with the following command.

```bash
python -m experiments.native_modality_v4.controller both \
  --arm interactive_memory --seed 42 --device cuda --output /workspace/v4-results/interactive_memory-42
```

The output contains the portable weights, optimizer measurements, compact panel metrics and compressed complete numerical action records. The learned live session uses a temporary SQLite-backed volume with the v3 capability check. Two fresh processes each deliver two synthetic arrival events without importing neural libraries. The second model request updates that same store, including the first two arrivals. A deliberately invalid candidate then tests rejection and image preservation.

Re-execute all saved trials, helpers, live changes and future events without loading model weights. A directory can contain several model subdirectories.

```bash
python -m experiments.native_modality_v4.controller_replay /path/to/v4-results
```

To load a standalone compact export and regenerate its 60 primary validation and test outputs and its four helper generations on CPU, run the following command. The strict flag requires byte-identical action streams and matching functional outcomes. Cross-device differences are reported by case.

```bash
python -m experiments.native_modality_v4.controller_verify_adapters \
  /path/to/v4-results/interactive_memory-42 --require-exact
```
