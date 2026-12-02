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
def main(dest):
    if dest.exists():raise ValueError("choose a new archive directory")
    obj=dest/"objects";obj.mkdir(parents=True)
    pack=dest/"native_modality_v3.tar.gz";paths={}
    sources=sorted(p for p in (V3/"results").rglob("*.jsonl") if p.is_file())
    if not sources:raise ValueError("missing raw results")
    sources.extend(V3/".runs"/name for name in ("fresh.jsonl","workbench.jsonl","combined.jsonl"))
    for p in sources:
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
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--dest",type=Path,required=True)
    main(p.parse_args().dest)
