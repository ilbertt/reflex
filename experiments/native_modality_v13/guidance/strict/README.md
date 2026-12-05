# Coarse topology sensitivity check

After the public v13 restore, run the supplemental fit, standalone build and paired C evaluation with the script below. Give the argument an empty directory on a volume with space for a 508 MB ELF and its intermediate objects. The timed phase runs after the fitting and fixed-execution phase and uses a single QEMU process.

```bash
bash experiments/native_modality_v13/reproduce.sh restore
bash experiments/native_modality_v13/guidance/strict/replay.sh /tmp/reflex13-strict-replay
```

The replay compares all four fitted outputs and the isolated image build receipt with the external evidence before scoring. The fit applies both target and candidate exclusions to historical v10–12 trajectories. Its topology inventory reports hashes by role and split. The exported ranker, training manifest, row inventory and filter report are under `.runs/evidence/strict/learned`. The branch's primary action ranker and boot images are used by the original experiment. The supplemental build uses identical source and original foundation/compact-head assets plus the refitted ranker header.

The figure for the 24 primary requests and the four transfer requests is computed separately in each cap from the new C and the existing primary A and C receipts. Numerical traces under the execution cap must match when replayed. The fresh timed decision can differ when a different clock crossing occurs. `paired-replay.json` retains those changes and measured resource use. This screen intentionally treats semantically different functions with identical operation structure as related.
