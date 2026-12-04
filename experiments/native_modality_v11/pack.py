"""Publish only the named, checksum-addressed research records; exclude machine snapshots and logs."""
import argparse
import gzip
import json
from pathlib import Path
import tarfile
from .assets import BASE,digest
from .bench.panel import cases

GROUP="native_modality_v11"
FILES={
    "gen":"candidate-audit.json candidate-origin-and-outputs.json.gz linked-candidate-coverage.json.gz search-ablation.json search-timing.json search-trials.json.gz v10-candidates.json.gz v10-diagnosis.json",
    "study":"comparisons.json.gz checkpoint.json.gz diagnostic-traces.json.gz diagnostics.json features.npz guest-preferences.json.gz guest-summary.json splits.json structural-summary.json summary.json text-timing.json text.json.gz",
    "machine":"fixture.json latency.json layouts.json numerical-path.json personalization-difference.json personalization-product.json protection.json ram.json sealed-direct.json sealed-firmware.json sealed-review.json sealed-structural.json standalone-metrics.json standalone.cast",
}
def pack(root,destination,manifest):
    expected={f"{kind}/{name}" for kind,files in FILES.items() for name in files.split()}
    for kind in ("study/guest","trials","challenge","review"):
        expected.update(f"{kind}/{c['id']}.json.gz" for c in cases())
    actual={p.relative_to(root).as_posix() for p in root.rglob("*") if not p.is_dir() or p.is_symlink()}
    if expected!=actual:raise ValueError(dict(missing=sorted(expected-actual),unexpected=sorted(actual-expected)))
    paths={};unique={}
    for rel in sorted(expected):
        path=root/rel
        if path.is_symlink() or not path.is_file():raise ValueError(rel)
        sha=digest(path);unique[sha]=path
        paths[f"experiments/{GROUP}/.runs/evidence/{rel}"]=dict(group=GROUP,sha256=sha,oid=sha,private=False,bytes=path.stat().st_size)
    with destination.open("xb") as f,gzip.GzipFile(filename="",fileobj=f,mode="wb",mtime=0) as g:
        with tarfile.open(fileobj=g,mode="w",format=tarfile.USTAR_FORMAT) as tar:
            for sha,path in sorted(unique.items()):
                entry=tarfile.TarInfo("objects/"+sha);entry.size=path.stat().st_size
                with path.open("rb") as src:tar.addfile(entry,src)
    info=dict(paths=paths,assets={GROUP:dict(name=destination.name,sha256=digest(destination))},release=BASE)
    manifest.write_text(json.dumps(info,indent=2,sort_keys=True)+"\n")
    print(len(paths),"paths,",len(unique),"objects,",digest(destination))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("data","archive","manifest"):p.add_argument("--"+key,type=Path,required=True)
    a=p.parse_args();pack(a.data,a.archive,a.manifest)
