"""Pack only explicit synthetic experimental records and inference exports into the Reflex release format."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re
import tarfile

V6=Path(__file__).resolve().parents[1]
GROUP="native_modality_v6"
SEED=r"(?:42|91|137)"
MODEL=rf"(?:joint|separate|typed|assembly)-{SEED}"
ALLOW=(
    rf"scheduler/{MODEL}(?:-reduced)?/(?:adapter\.safetensors|training\.json|records\.json\.gz|summary\.json)",
    r"scheduler/selection\.json",
    rf"binding/(?:joint|separate|typed)-{SEED}/(?:adapter\.safetensors|fit\.json|records\.json\.gz|summary\.json)",
    rf"binding/(?:direct|typed|factored_inline|assembly)-{SEED}\.json\.gz",
    r"binding/(?:corpus|baseline)\.json",r"binding-legacy/(?:summary\.json|records\.json\.gz)",
    rf"grounding/(?:joint|roles|typed)-{SEED}/(?:adapter\.safetensors|fit\.json|records\.json\.gz|summary\.json)",
    r"grounding/corpus\.json",rf"exact-binding/{SEED}/(?:adapter\.safetensors|fit\.json|records\.json\.gz|summary\.json)",
    r"pool/(?:linux|mac)/(?:records\.json\.gz|summary\.json)",
    rf"pool/(?:linux|mac)-(?:panel|crossover)/{MODEL}\.json\.gz",
    r"native/(?:linux|mac)(?:\.json|-pool(?:-pilot)?\.json\.gz)",
    r"worker/(?:linux|mac|linux-torch-parent)\.json",r"corpus/(?:scheduling|event-training)\.json\.gz",
)

def digest(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def pack(folder,dest):
    index={};objects={}
    for path in sorted(folder.rglob("*")):
        if path.is_dir():continue
        rel=path.relative_to(folder).as_posix()
        if path.is_symlink() or not any(re.fullmatch(r,rel) for r in ALLOW):raise ValueError(f"unlisted publication input: {rel}")
        oid=digest(path);objects[oid]=path
        index[f"experiments/{GROUP}/.runs/evidence/{rel}"]=dict(oid=oid,sha256=oid,bytes=path.stat().st_size,group=GROUP,private=False)
    for sub,n in (("binding",9),("scheduler",13),("exact-binding",3),("grounding",9)):
        if len(list((folder/sub).rglob("*.safetensors")))!=n:raise ValueError(f"incomplete {sub} exports")
    if len(list((folder/"corpus").glob("*.json.gz")))!=2:raise ValueError("missing corpus")
    with dest.open("xb") as stream,gzip.GzipFile(filename="",fileobj=stream,mode="wb",mtime=0,compresslevel=5) as gz:
        with tarfile.open(fileobj=gz,mode="w",format=tarfile.USTAR_FORMAT) as tar:
            for oid,p in sorted(objects.items()):
                member=tarfile.TarInfo("objects/"+oid);member.size=p.stat().st_size
                with p.open("rb") as src:tar.addfile(member,src)
    manifest=dict(release="https://github.com/ilbertt/reflex/releases/download/native-modality-v6-evidence",
                  assets={GROUP:dict(name=dest.name,sha256=digest(dest))},paths=index)
    (V6/"results/artifact-manifest.json").write_text(json.dumps(manifest,indent=2,sort_keys=True)+"\n")
    print(len(index),"published paths",digest(dest))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("folder",type=Path);p.add_argument("archive",type=Path);a=p.parse_args()
    pack(a.folder,a.archive)
