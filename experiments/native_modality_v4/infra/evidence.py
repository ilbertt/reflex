"""Pack only named research outputs in the existing Reflex content-addressed release format."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re
import tarfile

V4=Path(__file__).resolve().parents[1]
GROUP="native_modality_v4"

def digest(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def allowed(name):
    condition=r"(?:direct|progressive|assembly|memory|interactive|interactive_memory)-(?:42|91|137)(?:-without_date)?"
    rules=[
        r"screen/qwen7?\.jsonl",
        r"transfer/(?:progressive|assembly)(?:\.retention\.jsonl|\.jsonl|\.training\.json|\.summary\.json|\.safetensors)",
        rf"storage/{condition}/(?:adapter\.safetensors|training\.json|evaluation-summary\.json|evaluation\.json\.gz)",
        rf"request-encoder/{condition}/(?:adapter\.safetensors|training\.json|evaluation-summary\.json|evaluation\.json\.gz|(?:fit|evaluate)-encoder\.json)",
        r"request-encoder/(?:(?:fit|evaluate)-encoder-manifest|cold-verification)\.json",
        r"dataset/(?:v3-combined\.jsonl|storage-teachers\.json)",
    ]
    return any(re.fullmatch(rule,name) for rule in rules)

def pack(data, target, effects_manifest):
    index={}
    objects={}
    effect_entries=json.loads(effects_manifest.read_text()) if effects_manifest else {}
    for p in sorted(data.rglob("*")):
        if p.is_dir():continue
        name=p.relative_to(data).as_posix()
        if p.is_symlink() or not (allowed(name) or name in effect_entries):raise ValueError(f"unlisted evidence: {name}")
        key=digest(p)
        if name in effect_entries and key!=effect_entries[name]:raise ValueError(f"effect study artifact changed: {name}")
        path=f"experiments/native_modality_v4/.runs/evidence/{name}"
        index[path]=dict(oid=key,sha256=key,bytes=p.stat().st_size,private=False,group=GROUP)
        objects[key]=p
    if len(list((data/"storage").glob("*/adapter.safetensors")))!=21:raise ValueError("missing standard storage fits")
    if len(list((data/"request-encoder").glob("*/adapter.safetensors")))!=5:raise ValueError("missing pretrained feature fits")
    if target.exists():raise FileExistsError(target)
    with target.open("xb") as out,gzip.GzipFile(filename="",fileobj=out,mode="wb",mtime=0,compresslevel=5) as gz:
        with tarfile.open(fileobj=gz,mode="w",format=tarfile.USTAR_FORMAT) as tar:
            for oid,p in sorted(objects.items()):
                member=tarfile.TarInfo("objects/"+oid)
                member.size=p.stat().st_size
                with p.open("rb") as src:tar.addfile(member,src)
    manifest=dict(release="https://github.com/ilbertt/reflex/releases/download/native-modality-v4-evidence",
                  assets={GROUP:dict(name=target.name,sha256=digest(target))},paths=index)
    (V4/"results/artifact-manifest.json").write_text(json.dumps(manifest,indent=2,sort_keys=True)+"\n")
    print("Packed",len(index),"paths;",digest(target))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("data",type=Path);p.add_argument("target",type=Path)
    p.add_argument("--effects-manifest",type=Path);a=p.parse_args();pack(a.data,a.target,a.effects_manifest)
