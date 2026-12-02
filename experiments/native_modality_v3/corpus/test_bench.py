"""Regression checks independent of model generation or a GPU."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import struct
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from bench import specification, tapes, verify
from designs import designs
from build import compile_check, structure

def test_groups_and_paraphrases_stay_together():
    rows = list(designs())
    groups = defaultdict(set)
    shapes = defaultdict(set)
    for row in rows:
        groups[row["template_group"]].add(row["split"])
        shapes[structure(row["assembly"])].add(row["split"])
    assert all(len(splits) == 1 for splits in (*groups.values(), *shapes.values()))
    by_id = {r["id"]:r for r in rows}
    pairs = [r for r in rows if r["cohort"] == "paraphrase"]
    assert len(pairs) == 3
    for phrased in pairs:
        canonical = by_id[phrased["id"].removesuffix(".phrased")]
        assert canonical["split"] == phrased["split"] == "test"
        assert canonical["assembly"] == phrased["assembly"]
        assert canonical["prompt"] != phrased["prompt"]

def test_all_observable_laws_distinguished_on_public_hidden_and_fresh_tapes():
    # Project onto the region containing the union of all authorized writes.
    rows = list(designs())
    for hidden, seed in ((False,None),(True,None),(True,878301)):
        signatures = defaultdict(set)
        for row in rows:
            signature = hashlib.sha256()
            for state, pixels, tape in tapes(hidden,seed):
                for a,b,tick,keys in tape:
                    struct.pack_into("<II",state,0,a,b)
                    specification(row,state,pixels,tick,keys)
                    signature.update(state[:96])
                    signature.update(pixels[:688])
            signatures[signature.digest()].add(row["assembly"])
        assert len(signatures) == 179
        assert all(len(implementations)==1 for implementations in signatures.values())

def test_entropy_and_action_of_two_held_out_families():
    rows = {r["id"]:r for r in designs()}
    alarm = rows["v3.hysteresis_alarm.hysteresis.A"]
    hist = rows["v3.bit_histogram.count.4.0"]
    state = bytearray(65536)
    pixels = bytearray(76800)
    for sample, expected in ((191,0),(192,1),(48,1),(47,0)):
        struct.pack_into("<I",state,0,sample)
        specification(alarm,state,pixels,0,0)
        assert struct.unpack_from("<I",state,16)[0] == expected
        assert struct.unpack_from("<I",pixels)[0] == expected
    struct.pack_into("<4I",state,32,1,1,1,3)
    specification(hist,state,pixels,0,0)
    assert struct.unpack_from("<4I",state,64) == (0,3,0,1)
    assert struct.unpack_from("<4I",pixels) == (0,3,0,1)

def test_wrong_siblings_rejected_on_fresh_tape():
    archive = json.loads((HERE/"manifest.json").read_text())
    rows = {r["id"]:r for r in designs()}
    cases = (("v3.delay_display.distance.A.16","v3.delay_display.delta.A.16"),
             ("v3.event_bank.rise_delta.B.8","v3.event_bank.mix.B.8"),
             ("v3.raster_filter.multiply.A.4","v3.raster_filter.toggle.A.4"),
             ("v3.bit_histogram.count.4.2","v3.bit_histogram.count.4.0"))
    for target, wrong in cases:
        row=rows[target]
        bad=compile_check(rows[wrong])
        assert not verify(row,bytes.fromhex(bad["code_hex"]),seed=45677)["functional_pass"]
    assert archive["splits"] == {"train":142,"validation":16,"test":24}
