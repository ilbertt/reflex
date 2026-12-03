"""Rebuild the annotated numerical event corpus, with independent execution on every teacher row."""
import argparse
from dataclasses import replace
import gzip
import hashlib
import json
from pathlib import Path
from experiments.native_modality_v5 import suite
from experiments.native_modality_v5.device import World
from experiments.native_modality_v5.event_abi import A, Op
from experiments.native_modality_v5.suite_oracle import verify
from . import data, exact, ground, ground_data
from .device import BindingDevice, BIND, ADD_LITERAL, unpack

def encode(value):
    return json.dumps(value,default=lambda v:v.hex() if isinstance(v,bytes) else v,ensure_ascii=True,
                      separators=(",",":"),sort_keys=True,allow_nan=False).encode()

def digest(value):
    return hashlib.sha256(value).hexdigest()

class Registry:
    def __init__(self):
        self.items={}
    def add(self,value):
        key=digest(encode(value))
        if key not in self.items:self.items[key]=value
        return key

def fixture_receipt(fixture):
    initial,tape=fixture
    return dict(initial_sha256=digest(encode(initial)),events_sha256=digest(encode(tape)),event_count=len(tape))

def program_row(row,split,reg):
    c=row.case
    native=suite.setup(c);typed=suite.setup(c);scope=BindingDevice(typed,c.prompt,c.seed)
    catalog=unpack(scope.discover());initial_catalog=reg.add(catalog)
    before=digest(native.dump());program=data.teacher(row,native)
    teacher=[];receipts=[]; at_binding=None
    for p in program:
        action=list(map(int,p));typed_action=action
        if p[0]==A.REGISTER:
            catalog=unpack(scope.discover());at_binding=reg.add(catalog)
            ev=next(r for r in catalog[0] if r[1]==p[1] and r[4])
            h=next(r for r in catalog[1] if r[1]==p[2])
            typed_action=[BIND,ev[0],h[0],int(p[3])]
        elif tuple(p[:2])==(A.ADD,Op.CONST) and len(p)==3:
            hits=[r for r in catalog[2] if r[1]==p[2]]
            if len(hits)==1:typed_action=[ADD_LITERAL,hits[0][0]]
        canonical=native.step(action);result=scope.step(typed_action)
        if canonical[0]!=0 or result[0]!=0:raise ValueError((c.key,p,canonical,result))
        teacher.append(typed_action);receipts.append(list(result))
    if native.dump()!=typed.dump():raise ValueError((c.key,"two model encodings produced different policies"))
    fixture=suite.scenario(c)
    spec=c.spec
    if row.role==1:spec=replace(spec,wake=-1)
    if row.role==2:spec=replace(spec,source=-1)
    oracle=verify(replace(c,spec=spec),typed,fixture=fixture)
    if not oracle["success"]:raise ValueError((c.key,"independent oracle rejected the teacher"))
    return dict(id=c.key,split=split,cohort=c.cohort,law=c.law,prompt=c.prompt,seed=c.seed,role=row.role,
        before_sha256=before,after_sha256=digest(typed.dump()),fixture=fixture_receipt(fixture),
        entry_catalog=initial_catalog,staged_catalog=at_binding,canonical=program,typed=teacher,
        receipts=receipts,correct_events=oracle["correct_events"],total_events=oracle["offered"])

def exact_row(sample,split,reg):
    w=exact.fixture();scope=BindingDevice(w,sample.prompt,sample.seed,handle_base=sample.base)
    catalog=reg.add(unpack(scope.discover()))
    packet=[BIND,*sample.gold,1];rc=scope.step(packet)
    kinds=range(1,8)
    tape=[(kind,kind,0,0,10,64,0) for kind in kinds]
    outcomes=[list(w.deliver(e)) for e in tape]
    kind,slot,version=sample.expected
    assert rc[0]==0 and all(r[0]==0 and r[2]==(slot if e==kind else 0) for e,r in zip(kinds,outcomes))
    return dict(id=sample.seed,split=split,prompt=sample.prompt,handle_base=sample.base,catalog=catalog,
                mentions=sample.refs,mention_token_positions=sample.positions.tolist(),eligible_masks=sample.mask.tolist(),
                target_occurrences=sample.labels.tolist(),target=packet,expected_semantic=sample.expected,receipt=list(rc),
                delivered=tape,observed=outcomes)

def ground_row(item,split,by_seed,reg):
    c=item.c;fixtures={}
    for seed,(sub,roots) in by_seed.items():
        w,d,locations,tape=ground.state(item,sub);cat=unpack(d.discover());catalog=reg.add(cat)
        handlers=[locations[key] for key in roots]
        _,event_idx,handler_idx,_,_=ground.labels(item,cat,handlers)
        targets=[];receipts=[]
        for j,k in enumerate(item.pair):
            if k:
                op=[BIND,cat[0][int(event_idx[j])-1][0],cat[1][int(handler_idx[j])][0],1]
                rc=d.step(op);assert rc[0]==0
                targets.append(op);receipts.append(list(rc))
        # Fixed verified donor has gate 40 and stride 2. On the exploratory old
        # panel, label its independent COMPUTATION separately from requested behavior.
        target=replace(c,spec=replace(c.spec,gate=40,stride=2))
        check=verify(target,w,fixture=tape)
        if not check["success"]:raise ValueError((seed,c.key,"neural-donor oracle assembly failed"))
        requested=check if target.spec==c.spec else verify(c,w,fixture=tape)
        fixtures[seed]=dict(catalog=catalog,handler_slots=handlers,typed_targets=targets,receipts=receipts,
                            after_sha256=digest(w.dump()),correct_events=check["correct_events"],
                            requested_events_correct=requested["correct_events"],requested=requested["success"])
    return dict(id=c.key,split=split,cohort=c.cohort,prompt=c.prompt,seed=c.seed,
                annotation_available=split=="train",role_token_labels=list(item.roles) if split=="train" else None,
                kind_token_labels=list(item.category) if split=="train" else None,
                desired_event_roles=list(item.pair),fixture=fixture_receipt(tape),seed_specific=fixtures)

def build(v5):
    reg=Registry()
    primary={s:[program_row(r,s,reg) for r in rows] for s,rows in (
        ("train",data.support()),("validation",[data.Row(c) for c in suite.cases("validation")]),
        ("original_test",[data.Row(c) for c in suite.cases("test")]),("fresh_test",data.fresh()))}
    transport={s:[exact_row(r,s,reg) for r in rows] for s,rows in exact.cases().items()}
    recovered={seed:ground.recover(v5,seed) for seed in ground.SEEDS}
    libraries={str(s):dict(objects=sub,roots=list(roots),provenance=receipt) for s,(sub,roots,receipt) in recovered.items()}
    closure={str(s):(o,r) for s,(o,r,_) in recovered.items()}
    roles={s:[ground_row(r,s,closure,reg) for r in rows] for s,rows in (
        ("train",ground_data.train()),("fresh_test",ground_data.fresh()),("transfer",ground_data.transfer()))}
    data_audit=data.audit();role_audit=ground_data.audit()
    sets={"whole_program":primary,"exact_references":transport,"grounding":roles}
    report=dict(counts={name:{s:len(rows) for s,rows in group.items()} for name,group in sets.items()},
        numerical_catalogs=len(reg.items),program_split_audit=data_audit,grounding_split_audit=role_audit,
        verified_whole_program_trajectories=sum(map(len,primary.values())),
        verified_exact_registrations=sum(map(len,transport.values())),
        verified_neural_donor_trajectories=3*sum(map(len,roles.values())),
        donor_sources={k:v["provenance"] for k,v in libraries.items()})
    return dict(catalogs=reg.items,neural_donor_libraries=libraries,**sets),report

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--v5",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--receipt",type=Path,required=True);p.add_argument("--check",action="store_true");a=p.parse_args()
    corpus,summary=build(a.v5)
    payload=encode(corpus)
    # Match the gzip header on Linux and macOS: stable timestamp, no filename, no native OS code.
    import io
    buf=io.BytesIO()
    with gzip.GzipFile(filename="",fileobj=buf,mode="wb",mtime=0,compresslevel=6) as z:z.write(payload)
    data_bytes=buf.getvalue()
    summary.update(canonical_sha256=digest(payload),archive_sha256=digest(data_bytes),archive_bytes=len(data_bytes))
    receipt=json.dumps(summary,indent=2,sort_keys=True)+"\n"
    if a.check:
        if a.out.read_bytes()!=data_bytes or a.receipt.read_text()!=receipt:raise ValueError("published event corpus or receipt changed")
    else:
        a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_bytes(data_bytes);a.receipt.write_text(receipt)
    print(summary["counts"],summary["archive_bytes"],summary["archive_sha256"])
