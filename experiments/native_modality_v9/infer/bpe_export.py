"""Pack only the tokenizer's byte alphabet and merge rules, without prompt-dependent entries."""
import json
from pathlib import Path
import struct


def encode_byte(b):
    allowed=[*range(33,127),*range(161,173),*range(174,256)]
    if b in allowed: return chr(b)
    return chr(256+[i for i in range(256) if i not in allowed].index(b))


def pack_tokenizer(path,dest):
    tok=json.loads(Path(path).read_text());v=tok["model"]["vocab"]
    pairs=[]
    for rank,m in enumerate(tok["model"]["merges"]):
        a,b=m.split(" ") if isinstance(m,str) else m
        pairs.append((v[a],v[b],rank,v[a+b]))
    specials=[(o["content"].encode("ascii"),o["id"]) for o in tok["added_tokens"] if o["content"].isascii()]
    specials.sort(key=lambda t:(-len(t[0]),t[1]))
    data=bytearray(struct.pack("<4I",0x39455042,len(pairs),len(specials),0))
    assert all(encode_byte(i) in v for i in range(32,127))
    data+=struct.pack("<256I",*[v.get(encode_byte(i),0) for i in range(256)])
    for p in sorted(pairs):data+=struct.pack("<4I",*p)
    for word,idx in specials:
        if len(word)>=64:raise ValueError(word)
        data+=struct.pack("<II64s",idx,len(word),word)
    Path(dest).write_bytes(data)
