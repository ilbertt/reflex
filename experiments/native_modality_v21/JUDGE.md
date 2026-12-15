# G18 sealed judge

`select` reads only `id` and the six `public` rows. Probes, hidden cases, cohorts, family, and reference actions are ignored. The first candidate is always scored. Later candidates never replace an earlier public survivor. `stopped` defaults true and a false value is an incomplete non-survivor, not a skipped index.

Numeric actions go through `reflex.graph.lower` (ValueError caught, at most 96 rows) and `vm`. A `y is None` case expects rc 6, y 0, and unchanged state and input. A numeric expectation rejects overflow, input mutation, and a zero return used as a false overflow. Text candidates are judged only by the approved `check` interpreter.

`score` recomputes that public decision before trusting it. A mismatch is `public-recheck` and cannot be marked correct. Sealed pass/fail uses hidden cases and cohorts A-D, never training rows. `audit` reports exact action, canonical, topology, family, and normalized wording overlaps. Malformed candidates cannot win. Incomplete panels, missing hidden cases or invalid budgets stop the trial. First and coverage require the six public cases as well as hidden cases.
