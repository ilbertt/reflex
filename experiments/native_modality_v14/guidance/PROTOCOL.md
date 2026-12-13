# Paired numerical policy experiment

The primary endpoint is discovery under the study's common guest execution
and elapsed-time limits. This document fixes the training and diagnostic
procedures before fitting. The historical diagnostics below are secondary.

## What changes

The two policies share V13's queue of up to four typed actions, exact scoring
algorithm, hashed request bins 0–47 and probe history 97–121. Guide 0
uses the original graph and origin bins 48–96. Guide 1 replaces exactly
those bins with a fixed, bounded representation of the proposed numerical
graph, including operand provenance, producer and consumer relationships,
ordered ports and state references. Object slot numbers must be opaque to
guide 1. The input is the proposed graph and its numerical mutation origin.
Neither policy may see a reference graph, evaluator feedback from the future
or a task identifier.

The score network in each arm is a float32 122–24–1 ReLU MLP with 2,977
parameters. This also fixes the size of the two dense transforms. Charge
actual scoring time including feature extraction, count evaluations and
measure the full outcome even if the policies follow different paths.
Keep the same root source, proposal algorithm, tie order, review and
stopping rules when comparing the encodings. Fixed order, prompt shuffle
and answer shuffle remain available for attribution.

## Training

Use the V13 trainer's historical V10–12 example stream, numerical utility
labels, deduplication order and structural target folds. Exclude both
targets and proposals matching either the original V13 exclusions or the
independently supplied V14 row digest exclusions, before allocating folds.
Keep logs of the removals, inventory and split. Each distinct target
expression, with input and immediate leaves anonymized and commutative
arguments sorted, goes to development when its SHA-256 modulo 4 is zero.
This split groups target structures. Individual proposals can occur in
multiple contexts.

Use the same examples in the same order, weight initialization and
minibatch permutations for both fits within each seed. Reuse V13's MSE,
Adam at 0.001, batches of 128 and 80 epochs, with independent seeds
13, 37 and 73. Keep all six final models with no tuning or selection on
the new study. Use seed index 0 (13) where a single default is needed.
Report per-seed accuracy over differently valued proposals within the
same historical development prompt, averaging the per-prompt fractions
with half credit for ties.

## Diagnostics

* Repeat the six subtraction operand swaps from V13's alias audit. Count
  equal features and scores. Count feature collisions between unequal
  utility candidates within a development prompt and exact reply history.
* For each distinct retained development prompt and target, hold the
  prompt fixed and supply no origin or answer. Compare the target to
  typed numerical alternatives made by a single output operator change,
  a noncommutative operand reversal (including SELECT branches) or
  one reference reassignment to an earlier node. Report individual port
  results and the subset of edge changes switching between leaf and
  derived producers. Exclude CALL graphs from these behavioral comparisons.
  Keep an alternative only if an independent numerical interpreter
  distinguishes it on the fixed V10 sampling procedure. Report wins,
  losses and ties, with ties worth half a point. These are pairwise
  selection rates conditional on a supplied action pair. They measure
  neither unconstrained pointer generation nor full search success.
* Apply all permutations of the four object slots to callable graphs.
  Test exact feature and score equality, with the original policy as a
  sensitivity control. This tests the ranker under consistent renaming.
  It does not show that the upstream generator enumerates identical queues.
* Trace the historical V12 04.primary request with compact roots, synth 2,
  three answers, 10,000 execution limit and no time limit. Rebuild the
  score and selected queue index from the guest's transported numerical
  options on Linux. Compare fixed-order and permuted-context choices on
  those same options. Omit this diagnostic trace from the main timing.

If any diagnostic has no eligible pairs, report that denominator. Keep
unsuccessful comparisons. No diagnostic is a criterion for changing a
model or scoring a request as a successful discovery.
