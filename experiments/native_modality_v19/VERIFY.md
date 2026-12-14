# G18 verification

Independent numerical safety and layout checks for `reflex.graph.lower`. The only executor is `run` from `experiments.native_modality_v17.corpus.build.engines` (`fuel=50000`). The other engine returns are discarded. Predicted source is never executed. No network, model, or third-party code.

```text
python -m experiments.native_modality_v19.verify PAIRS RESULT_JSON
```

PAIRS is a JSON list of `{id, actions, public, hidden, ...}`. A case is `[xs, state, rc, result, newstate, afterxs]`. It passes when the first four fields of `run(lower(actions), xs, state)` equal `case[2:6]`. Exit 0 and `"ok": true` mean every check passed.

`relabel(actions, seed)` returns a complete six-word graph: permutation of actual value handles, permutation of non-entry block handles, reorder of those blocks, and an optional adjacent swap of independent IMM/LT/EQ nodes. Parameter order, edge order, terminators, function handles, and faulting or effectful nodes are unchanged. Handle-only permutation must lower to identical rows. Full relabel must preserve `(rc, result, newstate, afterxs)` on the corpus and on the oracle graphs.

The oracle is a finite grid of signed endpoints and small integers for ADD, SUB, MUL, DIV, MOD, LT, and EQ, plus hand-built graphs. Overflow is `R16_OVERFLOW` (6), not two's-complement wrap. DIV/MOD truncate toward zero; remainder is `a - quot*b`; a zero divisor is `R16_ZERO`. `LT(-1, 0) == 1`. Failures do not commit input or state. Also checked: i32 and u8 bounds, u8 round-trip, u8 out-of-range must not succeed as a wide i32, FREE then LOAD (`R16_STALE`), JZ both ways, a loop-carried sum, a register-15 swap cycle, scalar and reference CALL, factorial, deep recursion (`R16_STACK`), and a jump spin (`R16_FUEL`).

This is not a proof for every graph. Pure swaps are adjacent only. Function handles are not permuted. `INT_MIN % -1` must yield zero with the specified wide intermediate. Byte stores outside 0..255 must give a bounds error. The signed maximum plus one minus one must fail on the first addition, while adding the difference one minus one must succeed. Exhaustive testing covers the stated finite grid only.
