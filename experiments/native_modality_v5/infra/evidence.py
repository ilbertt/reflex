"""Publish synthetic measurements and inference tensors in the repository's checksummed pack format."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re
import tarfile

V5=Path(__file__).resolve().parents[1]
GROUP="native_modality_v5"
MODEL=r"(?:direct|interactive|flat|typed|progressive|assembly)-(?:42|91|137)(?:-limited|-warm)?"
GRAPH=r"(?:flat_inline|factored_inline|factored_typed)-(?:42|91|137)"
ALLOW=[
    r"diagnostics/(?:summary\.json|(?:effects|broad)\.jsonl)",r"corpus/teachers\.json\.gz",
    r"relational/summary\.json",r"relational/(?:42|91|137)/(?:records\.json\.gz|(?:helper|inline|memory)\.safetensors)",
    rf"models/{MODEL}/(?:adapter\.safetensors|training\.json|summary\.json|records\.json\.gz)",
    rf"graph/{GRAPH}/(?:adapter\.safetensors|fit\.json|records\.json\.gz)",
    rf"literal/{MODEL}\.json\.gz",rf"paired/(?:{MODEL}|{GRAPH})\.json\.gz",
    r"subgraph/(?:42|91|137)/(?:library\.json\.gz|(?:flat|typed)\.safetensors|(?:flat|typed)\.records\.json\.gz|summary\.json)",
    r"input-ablation/(?:summary\.json|records\.json\.gz)",r"profile\.json",
]

def digest(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def pack(folder,dest):
    index={};objects={}
    for path in sorted(folder.rglob("*")):
        if path.is_dir():continue
        rel=path.relative_to(folder).as_posix()
        if path.is_symlink() or not any(re.fullmatch(r,rel) for r in ALLOW):
            raise ValueError(f"unlisted publication input: {rel}")
        oid=digest(path);objects[oid]=path
        index[f"experiments/{GROUP}/.runs/evidence/{rel}"]=dict(oid=oid,sha256=oid,bytes=path.stat().st_size,group=GROUP,private=False)
    for sub,n in (("models",22),("graph",9),("relational",9)):
        if len(list((folder/sub).rglob("*.safetensors")))!=n:raise ValueError(f"incomplete {sub} exports")
    with dest.open("xb") as stream,gzip.GzipFile(filename="",fileobj=stream,mode="wb",mtime=0,compresslevel=5) as gz:
        with tarfile.open(fileobj=gz,mode="w",format=tarfile.USTAR_FORMAT) as tar:
            for oid,p in sorted(objects.items()):
                member=tarfile.TarInfo("objects/"+oid);member.size=p.stat().st_size
                with p.open("rb") as src:tar.addfile(member,src)
    manifest=dict(release="https://github.com/ilbertt/reflex/releases/download/native-modality-v5-evidence",
                  assets={GROUP:dict(name=dest.name,sha256=digest(dest))},paths=index)
    (V5/"results/artifact-manifest.json").write_text(json.dumps(manifest,indent=2,sort_keys=True)+"\n")
    print(len(index),"published paths",digest(dest))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("folder",type=Path);p.add_argument("archive",type=Path);a=p.parse_args()
    pack(a.folder,a.archive)
