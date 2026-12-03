"""Exercise a restored native adapter with lexical assembly and offline teachers disabled."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

from . import corpus, model


class Disabled:
    def __getattribute__(self, _):
        raise AssertionError("offline or lexical handler reached by native inference")

    def __getitem__(self, _):
        raise AssertionError("lexical opcode parser reached by native inference")

    def __call__(self, *_args, **_kwargs):
        raise AssertionError("training-only teacher reached by native inference")


def check(root):
    selected=json.loads((root/"summary.json").read_text())["selected"]
    emitter=model.Emitter(root/selected)
    if emitter.mode=="assembly":
        raise ValueError("expected native adapter")
    snapshots=json.loads((root/"demo.json").read_text())
    with patch.object(corpus,"teacher",Disabled()), patch.object(corpus,"clauses",Disabled()), \
         patch.object(model,"A",Disabled()), patch.object(model,"Op",Disabled()):
        for case in snapshots.values():
            packets,trace=emitter(case["prompt"],case["revision"])
            if packets!=case["packets"] or trace["error"] or not trace["numeric"]:
                raise AssertionError("native output differs after lexical parser disabled")
            if not all(type(value) is int for row in packets for value in row):
                raise TypeError("non-native output")
    print(f"{selected}: four fresh native streams with assembly and offline teachers disabled")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",required=True,type=Path)
    check(p.parse_args().out)
