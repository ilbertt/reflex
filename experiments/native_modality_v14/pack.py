"""Pack only the enumerated public research files into a content-addressed, reproducible archive."""
import argparse
import gzip
import json
from pathlib import Path
import tarfile
from .assets import RELEASE,digest

ROOT=Path(__file__).resolve().parent
GROUP=ROOT.name

def pack(data,archive,manifest):
    expected=set((ROOT/"results/evidence-files.txt").read_text().splitlines())
    actual={p.relative_to(data).as_posix() for p in data.rglob("*") if not p.is_dir() or p.is_symlink()}
    if expected!=actual:raise ValueError(dict(missing=sorted(expected-actual),unexpected=sorted(actual-expected)))
    paths={};unique={}
    for rel in sorted(expected):
        path=data/rel
        if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(data.resolve()):
            raise ValueError(f"invalid research artifact {rel}")
        oid=digest(path);unique[oid]=path
        paths[f"experiments/{GROUP}/.runs/evidence/{rel}"]=dict(group=GROUP,sha256=oid,oid=oid,private=False,bytes=path.stat().st_size)
    with archive.open("xb") as f,gzip.GzipFile(filename="",fileobj=f,mode="wb",mtime=0) as g:
        with tarfile.open(fileobj=g,mode="w",format=tarfile.USTAR_FORMAT) as tar:
            for oid,path in sorted(unique.items()):
                entry=tarfile.TarInfo("objects/"+oid);entry.size=path.stat().st_size
                with path.open("rb") as src:tar.addfile(entry,src)
    meta=dict(paths=paths,assets={GROUP:dict(name=archive.name,sha256=digest(archive))},release=RELEASE)
    manifest.write_text(json.dumps(meta,sort_keys=True,indent=2)+"\n")
    print(len(paths),"paths,",len(unique),"unique objects,",digest(archive))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("data","archive","manifest"):p.add_argument("--"+k,required=True,type=Path)
    a=p.parse_args();pack(a.data,a.archive,a.manifest)
