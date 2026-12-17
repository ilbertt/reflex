"""Extend the pinned guest in build output only; never edit a historical ABI."""
import os
import sys
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

from ...native_modality_v16.machine.build import derive
from ...native_modality_v25.guest import build as prior

ROOT = Path(__file__).resolve().parent


def core(out: Path) -> None:
    """Generate the same core for the UBSan harness and both boot layouts."""
    out.mkdir(parents=True, exist_ok=True)
    derive(prior.ROOT / "live_core.h", out / "live_core.h", [
        ("0x52323501", "0x52323601"),
        ("struct l25_data {", '#include "state26.h"\nstruct l25_data {\n    struct state26 unit;'),
        ("<=32768", "<=65536"),
        ("static int l25_valid(", '#include "actions26.inc"\nstatic int l25_valid('),
        ("if(s->format!=L25_FORMAT", "if(!valid26(&s->unit)||s->format!=L25_FORMAT"),
        ("s->rev=l25_current.rev+1;", """s->rev=l25_current.rev+1;
    if(l25_tx){s->unit.receipt=l25_tx;s->unit.committed=s->rev;}"""),
        ("s->rev=l25_current.rev;", """s->rev=l25_current.rev;
    s->unit.receipt=l25_current.unit.receipt;
    s->unit.committed=l25_current.unit.committed;"""),
        ("if(op==21)return", "if(op>=24)return mutate26(s,op,w,n);\n    if(op==21)return"),
        ("memset(f,0,sizeof(*f));", "memset(s->unit.names[slot],0,16);memset(f,0,sizeof(*f));"),
        ("if(!op)return n?1:0;", """if(!op)return n?1:0;
    if(op==30)return n?1:0;"""),
        ("out[0]=l25_cmd(in,count);", """if(count>=3&&!l25_fault&&in[0]>=31&&in[0]<=37)
        return immediate26(in,count,out);
    out[0]=l25_cmd(in,count);
    if(count==3&&in[0]==30&&!out[0]){
        int k=1+live_view(out+1);
        const struct state26 *u=l25_tx?&l25_work.unit:&l25_current.unit;
        memcpy(out+k,u,sizeof(*u));
        return k+sizeof(*u)/sizeof(int);
    }"""),
    ])
    derive(prior.ROOT.parent / "core_test.c", out / "core_test.c", [
        ('#include "guest/live_core.h"', '#include "live_core.h"'),
        ("l25_init=l25_tx", "memset(jobs26,0,sizeof jobs26);l25_init=l25_tx"),
    ])


def prepare(out: Path, probe: bool) -> None:
    prior.prepare(out, probe)
    core(out)
    derive(prior.ROOT / "transport25.inc", out / "transport25.inc", [])
    derive(prior.ROOT / "paint25.inc", out / "paint25.inc", [
        ("REFLEX PERSONAL", "REFLEX / 26"),
    ])


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    for key in ("source", "include", "asset", "flag"):
        parser.add_argument("--" + key, action="append", default=[])
    parser.add_argument("--fixture", action="store_true")
    parser.add_argument("--firmware-layout", action="store_true")
    args = parser.parse_args()
    for n in range(18, 24):
        weight = Path(os.environ[f"REFLEX_V{n}_STUDENT"]).resolve(strict=True)
        with weight.open("rb") as stream:
            if stream.read(4) != f"R{n}S".encode():
                raise RuntimeError(f"Incorrect resident student {n}")
        args.asset.append(f"student{n}={weight}")
    if args.fixture:
        args.flag.append("-DCUT20_FIXTURE")
    includes = [args.out_dir, ROOT, prior.ROOT]
    includes.extend(ROOT.parents[1] / f"native_modality_v{n}" / "guest" for n in range(23, 19, -1))
    includes.extend([ROOT.parents[1] / "native_modality_v19", ROOT.parents[1] / "native_modality_v18"])
    with patch.object(prior.v17, "prepare", prepare):
        image = prior.v17.build(args.out_dir, args.source, [*includes, *args.include],
                                args.asset, args.fixture, args.flag, args.firmware_layout)
        print(image.rename(image.with_name(image.name.replace("v17", "v26"))))


if __name__ == "__main__":
    if sys.argv[1:2] == ["core"]:
        core(Path(sys.argv[2]))
    else:
        main()
