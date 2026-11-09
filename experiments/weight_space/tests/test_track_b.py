import numpy as np

from weight_space.track_b import OPS, Spec, encode, execute_spec, feature, make_specs


def test_track_b_labels_execute_and_features_are_deterministic():
    for split in ("train", "val", "ood"):
        specs = make_specs(split, 16)
        for s in specs:
            word = encode(s)
            regs, pc, stored = execute_spec(s, word)
            assert len(regs) == 32 and pc % 2 == 0
            assert np.array_equal(feature(s), feature(s))
            assert feature(s).shape == (157,)


def test_unseen_combinations_and_signed_ranges():
    train = make_specs("train", 32)
    ood = make_specs("ood", 32)
    assert not ({encode(s) for s in train} & {encode(s) for s in ood})
    assert any(s.imm < 0 for s in ood)
    assert any(abs(s.imm) > 16 for s in ood)
