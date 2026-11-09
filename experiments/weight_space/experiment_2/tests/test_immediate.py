import torch

from weight_space.track_b import Spec, encode, execute_spec
from wsp2.immediate import Decoder, bits_of


def test_no_whole_word_codebook_and_decoder_shapes():
    for kind in ("bitwise", "hierarchical", "field"):
        model = Decoder(kind, (-2048, -1, 0, 1, 2047))
        oh, rh, h = model.common(torch.zeros(2, 157))
        assert oh.shape == (2, 8) and [r.shape for r in rh] == [(2, 32)] * 3
        assert not hasattr(model, "words")


def test_signed_immediate_extremes_execute():
    for spec in (Spec("addi", 31, 30, 0, -2048), Spec("addi", 1, 2, 0, 2047),
                 Spec("beq", 0, 1, 2, -4096), Spec("bne", 0, 1, 2, 4094),
                 Spec("lui", 5, 0, 0, -524288)):
        word = encode(spec); execute_spec(spec, word)


def test_bit_conversion_is_twos_complement():
    assert bits_of([-1])[0].tolist() == [1] * 20
    assert bits_of([-2048])[-1, 8:12].tolist() == [0, 0, 0, 1]
