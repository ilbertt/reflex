"""Generate and execute every new v3 reference; audit split membership before training."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from difflib import SequenceMatcher
import hashlib
import json
from pathlib import Path
import re
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from bench import verify
from designs import designs
from convert import convert
from kernel import _encode
from reference import assemble
import wire

def sha(buf):
    return hashlib.sha256(buf).hexdigest()

def compile_check(row):
    stream=convert(row["assembly"])
    code=_encode(stream)
    upstream=assemble(row["assembly"])
    for label,image in (("native",code),("assembly",upstream)):
        correct=verify(row,image)
        if not correct["functional_pass"]: raise ValueError(f"{row['id']} {label}: {correct}")
    if verify(row,bytes.fromhex("31c0cd80"))["functional_pass"]:
        raise ValueError(f"false positive on empty frame: {row['id']}")
    return dict(**row,native=wire.symbols(stream),code_hex=code.hex(),upstream_code_hex=upstream.hex(),
                code_sha256=sha(code),source_sha256=sha(row["assembly"].encode()),
                verification={"reference_frames_per_encoder":correct["frames"],"blank_rejected":True})

def structure(source):
    labels=set(re.findall(r"^([a-zA-Z_]\w*):",source,re.M))
    for label in sorted(labels):
        source=re.sub(r"\b"+re.escape(label)+r"\b","LABEL",source)
    source=re.sub(r"\b(?:0x[0-9a-fA-F]+|\d+)\b","IMM",source)
    source=re.sub(r"\b(?:e(?:ax|bx|cx|dx|si|di|bp|sp)|r\d+d)\b","R32",source)
    source=re.sub(r"\b(?:r(?:ax|bx|cx|dx|si|di|bp|sp)|r\d+)\b","R64",source)
    return tuple(line.strip() for line in source.splitlines() if line.strip())

def read(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]

def audit(rows,content):
    by_split=defaultdict(set)
    for r in rows:
        for key in (r["template_group"],r["prompt"],r["code_sha256"],structure(r["assembly"])):
            by_split[key].add(r["split"])
    if any(len(s)>1 for s in by_split.values()): raise ValueError("related programs cross splits")
    v2=HERE.parents[1]/"native_modality_v2"
    v1=HERE.parents[1]/"native_modality_v1"
    old=read(v2/"data/verified.jsonl")+read(v2/"transfer/practice.jsonl")
    for filename in ("verified","expansion","challenge","blind"): old+=read(v1/f"dataset/{filename}.jsonl")
    old_hashes={r["code_sha256"] for r in old}
    old_shapes={structure(r["assembly"]) for r in old}
    if any(r["code_sha256"] in old_hashes or structure(r["assembly"]) in old_shapes for r in rows):
        collided=[r["id"] for r in rows if r["code_sha256"] in old_hashes or structure(r["assembly"]) in old_shapes]
        raise ValueError(f"new reference duplicated an archived program: {collided}")
    # Restrict numerical nearest-neighbor reporting to the actual baseline + new training pool.
    train=read(v2/"data/verified.jsonl")+rows
    train_shapes={structure(r["assembly"]):r["id"] for r in train if r["split"]=="train"}
    nearest={}
    negatives={}
    for r in rows:
        if r["split"]!="train":
            s=structure(r["assembly"])
            similarity,peer=max((SequenceMatcher(None,s,t,autojunk=False).ratio(),name) for t,name in train_shapes.items())
            nearest[r["id"]]={"training_id":peer,"typed_instruction_similarity":round(similarity,4)}
        # Replace one output address with a neighboring pixel. This preserves construction,
        # computes the same arithmetic, and exposes a framebuffer or state-copy verifier bug.
        altered=r["assembly"].replace("[r15+rcx*4+640]","[r15+rcx*4+1280]").replace("[r15+rcx*4]","[r15+rcx*4+640]").replace("[r15],","[r15+12],")
        if altered==r["assembly"]: raise ValueError(r["id"])
        result=verify(r,_encode(convert(altered)))
        if result["functional_pass"]: raise ValueError(f"misdirected draw accepted for {r['id']}")
        negatives[r["id"]]=result["frames"]
    group_counts=Counter((r["cohort"],r["template_group"]) for r in rows if r["split"]=="test")
    return dict(corpus_sha256=sha(content),rows=len(rows),unique_images=len({r["code_sha256"] for r in rows}),
                splits=dict(Counter(r["split"] for r in rows)),
                test_cohort_counts=dict(Counter(r["cohort"] for r in rows if r["split"]=="test")),
                test_cohort_groups=dict(Counter(cohort for cohort,group in group_counts)),
                validation_cohort_counts=dict(Counter(r["cohort"] for r in rows if r["split"]=="validation")),
                reference_frames_per_encoder=sum(r["verification"]["reference_frames_per_encoder"] for r in rows),
                blank_rejections=len(rows),misdirected_draw_rejections=len(negatives),
                historical_unique_images_checked=len(old_hashes),historical_exact_image_matches=0,
                historical_typed_structure_matches=0,cross_split_exact_images=0,cross_split_exact_typed_structures=0,
                nearest_train=nearest,rows_manifest=[{k:r[k] for k in ("id","family","split","cohort","template_group","code_sha256","source_sha256")} for r in rows])

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--manifest",type=Path,default=HERE/"manifest.json")
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--check",action="store_true",help="require a byte-identical frozen manifest")
    args=parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows=list(pool.map(compile_check,designs(),chunksize=2))
    content="".join(json.dumps(r,separators=(",",":"))+"\n" for r in rows).encode()
    report=audit(rows,content)
    manifest=json.dumps(report,indent=2,sort_keys=True)+"\n"
    if args.check and manifest!=args.manifest.read_text(): raise ValueError("frozen corpus changed")
    if not args.check: args.manifest.write_text(manifest)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_bytes(content)
    print(report["splits"], report["test_cohort_counts"],report["corpus_sha256"])

if __name__=="__main__": main()
