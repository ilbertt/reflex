"""Publish only the named synthetic research records and model readouts."""
import argparse
import gzip
import json
from pathlib import Path
import tarfile
from experiments.native_modality_v6.infra.evidence import digest

GROUP="native_modality_v9"

def allowed():
    paths=set()
    def add(prefix,names):paths.update(prefix+"/"+n for n in names.split())
    add("firmware","firmware.json layout.json mechanisms.json")
    add("grammar","grammar-demo.json grammar.cast guest-held.json.gz guest-summary.json")
    add("guest","guest-held.json.gz guest-summary.json protection.json timing.json")
    add("infer","guest-lm-summary.json guest-lm.json.gz layout.json lm_layout.h numerical-summary.json numerical.json.gz quant-screen.json selection.json tokenization.json")
    add("learn","comparisons.json features-float.npz features-quant.npz float-held.json.gz followup-summary.json followup.json.gz grammar-guest-summary.json grammar-guest.json.gz head.bin native-legal.json.gz native-raw.json.gz native-summary.json selection.json summary.json support.json.gz test-source.json.gz text-baseline.json.gz v8-baseline.json.gz")
    for mode in ("pointer","lora","closed"):
        for seed in (42,91,137): add(f"learn/{mode}-{seed}","config.json dev.json.gz fit.json head.safetensors held.json.gz")
    add("live","standalone.cast standalone.json")
    add("predicates","137.safetensors 42.safetensors 91.safetensors corpus.json.gz guest-predicates.json interventions.json predicate.bin predicate.cast projected-features.npz records.json.gz summary.json")
    add("screen","screen-qwen.json screen-smol.json screen-tiny.json")
    return paths

def pack(data,archive,manifest):
    actual={p.relative_to(data).as_posix() for p in data.rglob("*") if not p.is_dir() or p.is_symlink()}
    if actual!=allowed():raise ValueError(dict(missing=sorted(allowed()-actual),extra=sorted(actual-allowed())))
    files={};index={}
    for rel in sorted(actual):
        p=data/rel
        if not p.is_file() or p.is_symlink():raise ValueError(rel)
        h=digest(p);files[h]=p
        index[f"experiments/{GROUP}/.runs/evidence/{rel}"]=dict(group=GROUP,private=False,oid=h,sha256=h,bytes=p.stat().st_size)
    with archive.open("xb") as dest,gzip.GzipFile(filename="",fileobj=dest,mode="wb",mtime=0,compresslevel=5) as gz:
        with tarfile.open(fileobj=gz,mode="w",format=tarfile.USTAR_FORMAT) as tar:
            for h,p in sorted(files.items()):
                entry=tarfile.TarInfo("objects/"+h);entry.size=p.stat().st_size
                with p.open("rb") as f:tar.addfile(entry,f)
    meta=dict(release="https://github.com/ilbertt/reflex/releases/download/native-modality-v9-evidence",
              assets={GROUP:dict(name=archive.name,sha256=digest(archive))},paths=index)
    manifest.write_text(json.dumps(meta,sort_keys=True,indent=2)+"\n")
    print(len(index),"paths",archive.stat().st_size,"bytes",digest(archive))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("data","archive","manifest"):p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args();pack(a.data,a.archive,a.manifest)
