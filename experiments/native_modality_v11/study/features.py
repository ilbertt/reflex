"""Encode only the held natural-language utterances with the frozen models."""
import argparse
from pathlib import Path
from ..bench.panel import cases
from ..gen.host import encode_prompts

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("lib","base","out"):p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--replay",action="store_true")
    a=p.parse_args()
    encode_prompts(sorted({r["prompt"] for r in cases()}),a.lib,a.base,a.out,a.replay)
