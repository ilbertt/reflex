"""Write only enumerated research evidence to the repository's content-addressed release."""
import argparse
import gzip
import json
from pathlib import Path
import tarfile
from .assets import digest

GROUP="native_modality_v10"


def allowed():
    paths=set()
    def add(folder,names):
        paths.update(folder+"/"+x for x in names.split())
    add("linux","native-linux-summary.json native-linux.json.gz")
    add("compact","weights.bin weights.h weights.json")
    add("infer","layout.json lm_layout.h")
    add("router","calibration.json router.bin")
    add("perf","verified.json rowblock/paired.json")
    for mode in ("baseline","reuse","rowblock"):add("perf/"+mode,"records.json.gz summary.json")
    for folder in ("panel","final-panel"):add(folder,"records.json.gz summary.json")
    add("examples","guest-examples.json.gz summary.json")
    add("demo","standalone.cast standalone.json")
    add("firmware","firmware.json layout.json protection.json ram-higher.json ram.json reflex10-primary-memory.json")
    add("machine","fixture.json primary.json property.json release.json")
    add("routine","routine-summary.json routine.json.gz")
    add("recall","anchor-features.npz native-audit.json recall.bin records.json.gz summary.json guest-recall.json.gz guest-recall-summary.json")
    add("learn","beam-audit.json compact.bin corpus.json.gz diagnostics.json distillation-cost.json.gz distilled.bin fit-summary.json foundation.bin held-features.npz held-summary.json held.json native-audit.json secondary-features.npz secondary-panel.json selection.json support-features.npz text.json.gz")
    add("learn/secondary","compact.bin foundation.bin summary.json")
    add("learn/link","codec.json corpus.json.gz features.npz head.bin input.json.gz native-audit.json summary.json guest.json.gz guest-summary.json")
    for seed in (42,91,137):
        add("learn/link",f"{seed}.json.gz {seed}.safetensors")
        for arm in ("foundation","compact","distilled"):
            name=f"{arm}-{seed}"
            add("learn/"+name,"codec.json dev.json.gz head.safetensors held.json.gz support.json.gz")
            if arm!="distilled":
                add("learn/secondary",f"{name}-invariant.json.gz {name}-original.json.gz {name}.safetensors")
    return paths


def pack(root,dest,manifest):
    actual={p.relative_to(root).as_posix() for p in root.rglob("*") if not p.is_dir() or p.is_symlink()}
    if actual!=allowed():raise ValueError(dict(missing=sorted(allowed()-actual),extra=sorted(actual-allowed())))
    entries={};files={}
    for rel in sorted(actual):
        path=root/rel
        if not path.is_file() or path.is_symlink():raise ValueError(rel)
        h=digest(path);files[h]=path
        entries[f"experiments/{GROUP}/.runs/evidence/{rel}"]=dict(group=GROUP,private=False,oid=h,sha256=h,bytes=path.stat().st_size)
    with dest.open("xb") as stream,gzip.GzipFile(filename="",fileobj=stream,mode="wb",mtime=0,compresslevel=5) as gz:
        with tarfile.open(fileobj=gz,mode="w",format=tarfile.USTAR_FORMAT) as tar:
            for h,path in sorted(files.items()):
                entry=tarfile.TarInfo("objects/"+h);entry.size=path.stat().st_size
                with path.open("rb") as f:tar.addfile(entry,f)
    meta=dict(release="https://github.com/ilbertt/reflex/releases/download/native-modality-v10-evidence",
              assets={GROUP:dict(name=dest.name,sha256=digest(dest))},paths=entries)
    manifest.write_text(json.dumps(meta,sort_keys=True,indent=2)+"\n")
    print(len(entries),"logical paths,",len(files),"distinct objects,",dest.stat().st_size,"bytes,",digest(dest))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("data","archive","manifest"):p.add_argument("--"+key,type=Path,required=True)
    a=p.parse_args();pack(a.data,a.archive,a.manifest)
