"""Learned arena-word edits. Only the emitted numeric stream supplies operation, offset and value."""
import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import tempfile

import kernel_adapter
from kernel import Op, Reply, Status, command
from native_path import wire

HERE = Path(__file__).resolve().parent
READ, WRITE = 66, 67
REGION = wire.REGION + 1
PREFIX = ("Modify authorised application state. Use the numerical control channel for one 4-byte arena word. "
          "A is at byte 0, B at byte 4, position at byte 16, velocity at byte 20. Request: ")
NAMES = {0:"A",4:"B",8:"arena byte 8",12:"arena byte 12",16:"position",20:"velocity"}
VALUES = [-8,-3,-1,0,1,2,3,4,5,7,9,12,16,24,31,42,63,64,127,255]
SENTINEL = 0xa69b751d


@dataclass(frozen=True)
class Edit:
    op: int
    offset: int
    value: int | None = None

    def words(self):
        words = [self.op,REGION,wire.MEM32,wire.IMM,*wire.integer(self.offset)]
        if self.value is not None:
            words.extend([wire.IMM,*wire.integer(self.value)])
        return words+[wire.COMMIT]

    def as_dict(self):
        return dict(operation="read" if self.op==READ else "write",region=1,
                    offset=self.offset,width=4,value=self.value)


def decode(words):
    """Validate the entire numeric transaction before performing any operation."""
    if not isinstance(words,list) or not 6 <= len(words) <= 16 or any(type(w) is not int for w in words):
        raise ValueError("invalid control length or symbol")
    if words[0] not in (READ,WRITE) or words[1:4] != [REGION,wire.MEM32,wire.IMM] or words[-1] != wire.COMMIT:
        raise ValueError("expected arena u32 read/write and commit")

    def number(i):
        start,raw,shift=i,0,0
        while i<len(words)-1 and wire.MORE<=words[i]<wire.MORE+128 and shift<35:
            raw |= (words[i]-wire.MORE)<<shift
            i+=1
            shift+=7
        if i>=len(words)-1 or not wire.LAST<=words[i]<wire.LAST+128:
            raise ValueError("invalid numeric operand")
        raw |= (words[i]-wire.LAST)<<shift
        value=(raw>>1)^-(raw&1)
        if wire.integer(value)!=words[start:i+1]:
            raise ValueError("noncanonical numeric operand")
        return value,i+1

    offset,i=number(4)
    if not 0<=offset<=65532 or offset%4:
        raise ValueError("offset must identify an aligned arena word")
    value=None
    if words[0]==WRITE:
        if i==len(words)-1 or words[i]!=wire.IMM:
            raise ValueError("missing write value")
        value,i=number(i+1)
        if not -(1<<31)<=value<(1<<32):
            raise ValueError("value does not fit a 32-bit word")
    if i!=len(words)-1:
        raise ValueError("trailing or missing fields")
    return Edit(words[0],offset,value)


def read_word(session, offset, version):
    reply=session.request(Op.READ,struct.pack("<HII",1,offset,4),version)
    return struct.unpack("<I",reply.body)[0]


def apply_words(session, words, expected_version):
    record=dict(ok=False,applied=False,expected_version=expected_version)
    try:
        action=decode(words)
        record["decoded"]=action.as_dict()
        before=read_word(session,action.offset,expected_version)
        record["before"]=before
        if action.op==READ:
            record.update(ok=True,after=before,version=expected_version,status="read")
            return record
        body=struct.pack("<HII",1,action.offset,action.value & 0xffffffff)
        reply=session.request(Op.WRITE,body,expected_version)
        record.update(applied=True,version=reply.version)
        after=read_word(session,action.offset,reply.version)
        record.update(after=after,ok=after==(action.value & 0xffffffff),status="written")
    except ValueError as exc:
        record.update(status="readback_failed" if record["applied"] else "refused",error=str(exc))
    return record


def generate_and_apply(engine, session, request, *, max_tokens=24, expected_version=None):
    # Pin revision BEFORE model inference. A changed application must cause a
    # stale-revision refusal, even if the subsequent write would otherwise fit.
    try:
        version=session.request(Op.OBSERVE).version
    except ValueError as exc:
        return dict(request=request,ok=False,applied=False,status="refused",
                    expected_version=expected_version,error=str(exc),generated_ids=[])
    if expected_version is not None and version!=expected_version:
        return dict(request=request,ok=False,applied=False,status="refused",error="stale requested version",
                    expected_version=expected_version,observed_version=version,generated_ids=[])
    generation,=engine.generate([PREFIX+request],max_tokens,constrained=False)
    words=generation["ids"]
    record=dict(request=request,generated_ids=words,stop_reason=generation["stop_reason"],
                expected_version=version,ok=False,applied=False,
                generation_s=generation.get("generation_s"),model_passes=generation.get("passes"))
    if generation["stop_reason"]!="commit":
        record.update(status="refused",error="model did not commit a control command")
    else:
        record.update(apply_words(session,words,version))
    return record


class Fixture:
    """Use the actual SQLite/RCTL service on a disposable program, without inference."""
    def __init__(self,path,*,grant=(0,64)):
        self.store=kernel_adapter.kernel(path)
        program=[wire.BLOCK,wire.HANDLE+1,wire.OPS["xor"],wire.REG32,wire.REG32,wire.OPS["yield"],wire.COMMIT]
        reply=kernel_adapter.install(self.store,program,initial=bytes(64),grant=grant)
        if reply.status!=Status.OK:
            raise RuntimeError(f"fixture install failed: {reply.status.name}")
        self.pid,self.cap=reply.program,reply.body

    def request(self,op,body=b"",version=0):
        reply=Reply.unpack(self.store.dispatch(command(op,self.pid,self.cap,version,body)))
        if reply.status!=Status.OK:
            raise ValueError(f"kernel {op.name} returned {reply.status.name}")
        return reply


def dataset_rows():
    rows=[]
    fields=list(NAMES.items())
    def add(split,action,text,kind):
        rows.append(dict(id=f"edit-{len(rows):04d}",family="arena_control",split=split,
                         prompt=PREFIX+text,request=text,native=action.words(),assembly="",
                         target=action.as_dict(),subset=kind))
    for i,(off,name) in enumerate(fields):
        # Reads hold out phrasing. There are deliberately only six read targets.
        for text in [f"Read {name}.",f"Read the word at byte {off}.",f"Inspect {name}.",
                     f"Return the contents at offset {off}.",f"Show {name}.",f"Read arena offset {off}."]:
            add("train",Edit(READ,off),text,"supervised_read")
        add("validation",Edit(READ,off),f"Look up the current value of {name}.","read_paraphrase")
        add("test",Edit(READ,off),f"What word is stored at byte {off}?","read_paraphrase")
        for j,value in enumerate(VALUES):
            act=Edit(WRITE,off,value)
            # Split the Cartesian product itself before generating wording.
            bucket=(i*3+j)%10
            if bucket==0:
                add("validation",act,f"Put {value} into {name}.","unseen_pair_and_paraphrase")
            elif bucket==1:
                add("test",act,f"Change {name} so it contains {value}.","unseen_pair_and_paraphrase")
            else:
                for text in [f"Set {name} to {value}.",f"Write {value} at byte {off}.",
                             f"Store {value} in {name}."]:
                    add("train",act,text,"supervised_write")
    return rows


def reset_fixture(session):
    v=session.request(Op.OBSERVE).version
    # A per-offset sentinel reveals accidental reads/writes of a nearby word.
    initial=b"".join(struct.pack("<I",SENTINEL+i) for i in range(16))
    reply=session.request(Op.WRITE,struct.pack("<HI",1,0)+initial,v)
    return initial,reply.version


def trial(session, row, words, stop_reason):
    before,v=reset_fixture(session)
    if stop_reason=="commit":
        result=apply_words(session,words,v)
    else:
        result=dict(ok=False,applied=False,status="refused",error="no commit",expected_version=v)
    obs=session.request(Op.OBSERVE)
    after=session.request(Op.READ,struct.pack("<HII",1,0,len(before)),obs.version).body
    target=row["target"]
    expected=bytearray(before)
    expected_write=target["operation"]=="write"
    if expected_write:
        struct.pack_into("<I",expected,target["offset"],target["value"]&0xffffffff)
    needed=struct.unpack_from("<I",expected,target["offset"])[0]
    decoded=result.get("decoded",{})
    correct=(result.get("ok",False) and decoded.get("operation")==target["operation"] and
             decoded.get("offset")==target["offset"] and after==expected and
             obs.version==v+int(expected_write) and result.get("after")==needed)
    result.update(functional_pass=correct,exact_words=words==row["native"],actual_version=obs.version)
    return result


def build_dataset(out):
    rows=dataset_rows()
    with tempfile.TemporaryDirectory() as tmp:
        session=Fixture(Path(tmp)/"verify.sqlite")
        for row in rows:
            result=trial(session,row,row["native"],"commit")
            if not result["functional_pass"]:
                raise RuntimeError(f"golden edit failed: {row['id']} {result}")
            row["verified"]=True
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in rows))
    return dict(rows=len(rows),splits=dict(Counter(r["split"] for r in rows)),
                sha256=hashlib.sha256(out.read_bytes()).hexdigest())


def evaluate(engine,rows,out,*,batch_size=12,max_tokens=24):
    records=[]
    with tempfile.TemporaryDirectory() as tmp,out.open("x") as log:
        session=Fixture(Path(tmp)/"eval.sqlite")
        for i in range(0,len(rows),batch_size):
            batch=rows[i:i+batch_size]
            generations=engine.generate([r["prompt"] for r in batch],max_tokens,constrained=False)
            for row,g in zip(batch,generations,strict=True):
                result=trial(session,row,g["ids"],g["stop_reason"])
                rec={k:row[k] for k in ("id","request","split","subset","target")}
                rec.update(g,**result)
                log.write(json.dumps(rec,separators=(",",":"))+"\n")
                records.append(rec)
            log.flush()
    summary={}
    for label in sorted({r["split"] for r in records}):
        for op in ("read","write"):
            cohort=[r for r in records if r["split"]==label and r["target"]["operation"]==op]
            summary[f"{label}_{op}"]=dict(n=len(cohort),passed=sum(r["functional_pass"] for r in cohort),
                                          executed=sum(r["ok"] for r in cohort))
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    subs=p.add_subparsers(dest="mode",required=True)
    data=subs.add_parser("dataset")
    data.add_argument("--out",type=Path,default=HERE/"dataset/edits.jsonl")
    for mode in ("evaluate","apply"):
        sub=subs.add_parser(mode)
        sub.add_argument("--backbone",required=True)
        sub.add_argument("--adapter",required=True)
        sub.add_argument("--out",type=Path,required=True)
        sub.add_argument("--max-tokens",type=int,default=24)
        if mode=="evaluate":
            sub.add_argument("--corpus",type=Path,default=HERE/"dataset/edits.jsonl")
            sub.add_argument("--splits",nargs="+",default=["validation","test"],choices=("train","validation","test"))
            sub.add_argument("--batch-size",type=int,default=12)
        else:
            sub.add_argument("--db",type=Path,required=True)
            sub.add_argument("--ticket",type=Path,required=True)
            sub.add_argument("--request",required=True)
            sub.add_argument("--expect-version",type=int)
    a=p.parse_args()
    if a.mode=="dataset":
        print(json.dumps(build_dataset(a.out)))
        return
    if a.out.exists():
        p.error("output already exists")
    from modeling import load_for_inference
    engine=load_for_inference(a.backbone,a.adapter,"native")
    a.out.parent.mkdir(parents=True,exist_ok=True)
    if a.mode=="evaluate":
        with a.corpus.open() as f:
            rows=[r for r in map(json.loads,f) if r["split"] in a.splits]
        summary=evaluate(engine,rows,a.out,batch_size=a.batch_size,max_tokens=a.max_tokens)
        a.out.with_suffix(".summary.json").write_text(json.dumps(summary,indent=2)+"\n")
        print(json.dumps(summary))
    else:
        # Use the terminal's existing ticket handling and kernel access. The
        # capability is never sent to the model, printed or stored in the log.
        spec=importlib.util.spec_from_file_location("_native_v1_edit_terminal",HERE/"terminal.py")
        terminal=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(terminal)
        session=terminal.Session(a.db)
        session.resume(a.ticket)
        record=generate_and_apply(engine,session,a.request,max_tokens=a.max_tokens,expected_version=a.expect_version)
        a.out.write_text(json.dumps(record,indent=2)+"\n")
        print(json.dumps(record))


if __name__=="__main__":
    main()
