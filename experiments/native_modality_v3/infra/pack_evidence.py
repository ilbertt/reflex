"""Build the public v3 JSONL evidence pack and its checksum manifest; use a private external destination."""
import argparse
import hashlib
import gzip
import json
from pathlib import Path
import shutil
import tarfile

V3=Path(__file__).resolve().parents[1]
ROOT=V3.parents[1]
TAG="native-modality-v3-evidence"
def digest(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def sources():
    files=sorted(p for p in (V3/"results").rglob("*.jsonl") if p.is_file())
    if not files:raise ValueError("missing raw results")
    files.extend(V3/".runs"/name for name in ("fresh.jsonl","workbench.jsonl","combined.jsonl","workbench-wording.jsonl"))
    return files

def check():
    manifest=json.loads((V3/"results/artifact-manifest.json").read_text())
    actual={str(p.relative_to(ROOT)):p for p in sources()}
    if actual.keys()!=manifest["paths"].keys():raise ValueError("record inventory differs")
    for name,p in actual.items():
        spec=manifest["paths"][name]
        if spec["sha256"]!=digest(p) or spec["bytes"]!=p.stat().st_size:raise ValueError(f"{name}: record bytes differ")
    print("Verified",len(actual),"archived record and corpus paths.")

def main(dest):
    if dest.exists():raise ValueError("choose a new archive directory")
    obj=dest/"objects";obj.mkdir(parents=True)
    pack=dest/"native_modality_v3.tar.gz";paths={}
    for p in sources():
        name=str(p.relative_to(ROOT))
        key=digest(p)
        if not (obj/key).exists():shutil.copyfile(p,obj/key)
        paths[name]=dict(oid=key,sha256=key,bytes=p.stat().st_size,private=False,group="native_modality_v3")
    with pack.open("wb") as stream, gzip.GzipFile(filename="",mode="wb",fileobj=stream,mtime=0,compresslevel=6) as compressed:
        with tarfile.open(fileobj=compressed,mode="w",format=tarfile.USTAR_FORMAT) as archive:
            for path in sorted(obj.iterdir()):
                member=tarfile.TarInfo("objects/"+path.name)
                member.size=path.stat().st_size
                member.mode=0o644
                with path.open("rb") as source:archive.addfile(member,source)
    m=dict(release=f"https://github.com/ilbertt/reflex/releases/download/{TAG}",assets={"native_modality_v3":dict(name=pack.name,sha256=digest(pack))},paths=paths)
    (V3/"results/artifact-manifest.json").write_text(json.dumps(m,indent=2,sort_keys=True)+"\n")
    print("Archived",len(paths),"record files, digest",digest(pack))
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dest",type=Path);mode.add_argument("--check",action="store_true")
    args=p.parse_args()
    if args.check:check()
    else:main(args.dest)
