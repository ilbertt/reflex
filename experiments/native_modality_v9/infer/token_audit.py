"""Test byte-offset and ID equivalence on ASCII punctuation, quantities and added tokens."""
import argparse
import ctypes
import random
from pathlib import Path
from tokenizers import Tokenizer
from .native import I32,Native
import numpy as np


def audit(source,library):
    model=Native(library);reference=Tokenizer.from_file(str(source/"tokenizer.json"))
    atoms=["Set","at","333","0.05","-", "+",";",":","=","\u0027re","I\u0027LL","  ","/","___","-9","MiB",
           "s","PERIOD","\u0027s","(1.0)","@cancel","#17","-2147483648","23%","5e3","\u0027"," A","!?A","   2",
           "<|im_start|>","<|im_end|>"]
    rng=random.Random(920)
    strings=[chr(i) for i in range(32,127)]+atoms+[rng.choice([""," ","  "]).join(rng.choices(atoms,k=rng.randint(2,12))) for _ in range(5000)]
    hits=0;tokens=0
    for s in strings:
        out=np.zeros(128,np.int32)
        n=model.api.lm_encode(s.encode("ascii"),out.ctypes.data_as(I32),128)
        tok=reference.encode(s,add_special_tokens=False)
        if n!=len(tok.ids) or list(out[:n])!=tok.ids or [model.api.lm_offset(i) for i in range(n)]!=[b for a,b in tok.offsets]:
            raise AssertionError((s,tok.ids,list(out[:n])))
        hits+=1;tokens+=n
    return dict(cases=hits,tokens=tokens,all_ids_and_ends_exact=True)

if __name__=="__main__":
    import json
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("source","lib","out"):p.add_argument("--"+key,type=Path,required=True)
    a=p.parse_args();stats=audit(a.source,a.lib);a.out.write_text(json.dumps(stats,indent=2,sort_keys=True)+"\n");print(stats)
