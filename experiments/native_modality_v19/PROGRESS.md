# v19 progress

Verified local HEAD, origin/main, the public main ref and the protected v18.1 tag agree at a5aee48f6ee7bba20a88b85b94077d84277d7cae. Historical v18 and v18.1 receipts remain separate. The reported v18.1 baseline passed the recovered-disk case. A fresh baseline replay is still required. No training has started. Keep physical devices disconnected.

## Baseline readiness

The historical release has 15 assets. Its verification receipt matches the archived SHA-256 and the v18.1 source exactly. This is a provenance check only. The new [baseline runner](baseline.sh) passed shell syntax review. Its remote execution is pending direct v19 authorization. No v19 run or GPU result is claimed.

The separate worker packages are local and unverified. Keep them intact until they have passed on Boat. No historical commit, tag or release needs to change.

1. Complete baseline.sh and archive its output. Keep the clean pinned checkout separate from v19 development. Verify the phase-zero gates before implementing learning.
2. Run bench, verify and mutations on Boat, plus test_bench, test_protocol, guest.test_lower and guest.goals. Confirm the three visible and 40 hidden examples per goal, the leakage audit and structural counts. Check the independent C traces against the unmodified VM. Freeze pairs, effect labels and validated alternative layouts by digest.
3. Resume the live pointer and resident model packages. Implement neural repair using both training mutations and generated failures. Require the pilot and export checks before the full comparisons.
4. Preselect and hash the resident adapter before live evaluation. Recheck storage and isolation, publish verified contributions, then run fresh generation from exported weights and a clean public checkout replay.
