# Whole-graph regeneration after counterexamples

This supplementary comparison separates generation from the original feedback reranker. The frozen combined-19 greedy graph starts every request. On public failure a small conditional GRU starts at a numerical beginning marker and predicts an entirely new G18 graph. No previous candidate or edit menu is fed as a target prefix. A compact histogram of the immediately previous output, length and termination flag accompanies 256 hashed word indicators. The feedback arm also receives the three public observations and expected effects encoded by correct.feedback. A matched independently trained blind arm sets the full feedback vector to zero. Both policies observe that a trial has failed through the decision to request another attempt.

The training examples are all verified positive graphs from the train-only correction trajectories. Each trajectory may have several positives. The two fits use seed 19, identical initialization and example draws, 200 AdamW updates of at most 32 examples, cosine decay from 0.004 to 0.0004, clipping at one and fixed last weights. Action cross entropy plus twice the mean field cross entropy trains a 128-channel GRU. A strict safetensors reload and equality check precede decoding. This experiment trains a small student from scratch and does not change the pretrained model. Each inference call checks numerical input and action-head tensor shapes.

Run on RunPod after the existing correction training stage.

```sh
python -m experiments.native_modality_v19.regenerate --pairs /root/pairs.json --models /root/run/models --vm /root/machine.so --out /root/run/repairs
```

The first regeneration is greedy. Subsequent regenerations sample each numerical head from the four highest scores at temperature 0.8. Each attempt starts from scratch and receives only the last attempt's observation. Stop on the first public pass, two seconds including cached initial proposal cost, or four proposals total. Up to 96 graph actions plus stop are permitted. Three public examples per executable candidate bound visible calls to twelve. Hidden tests enter independent Boat scoring only.

The feedback_regen.json and blind_regen.json files use the existing repair trace schema. The same stems identify safetensors exports. regeneration.json contains fitting and inference accounting. Report paired complete hidden performance on the same initial failures. Treat these two extra conditions as exploratory.
