"""Write the allowlisted v8 research release in the repository's existing restore format."""
import argparse
import gzip
import json
from pathlib import Path
import tarfile
from experiments.native_modality_v6.infra.evidence import digest

GROUP="native_modality_v8"


def allowed():
    files=set()
    def add(folder,names):
        files.update(folder+"/"+name for name in names.split())
    add("demo","standalone.cast standalone.json protection.json")
    add("images","baseline.elf normalized.elf improved.elf transformer.elf baseline-weights.json improved-weights.json")
    add("intent","ambiguity-edit.json.gz corpus.json.gz crossover.json.gz crossover-summary.json diagnostics.json.gz guest-panel.json.gz selection.json summary.json")
    for mode in ("control","paired","normalized","v7"):
        for seed in (42,91,137):
            name=f"{mode}-{seed}"
            if mode in ("control","paired"):
                add("intent/"+name,"adapter.safetensors fit.json codec.json")
            for split in ("kimi","test","validation"):
                files.add(f"intent/{name}-{split}.json.gz")
    add("parity","guest-parity.json guest-parity-records.json.gz guest-parity-stages.json.gz")
    add("performance","performance.json performance-records.json.gz")
    add("port","neural-native.json neural-native-records.json.gz")
    add("live","live-language.json")
    add("transformer","head.safetensors transformer.json guest-transformer.json guest-transformer-records.json.gz transformer-live.cast transformer-live.json")
    add("transformer/source","stories260K.bin tok512.bin")
    return files


def pack(root,destination,manifest):
    paths={p.relative_to(root).as_posix() for p in root.rglob("*") if not p.is_dir() or p.is_symlink()}
    expected=allowed()
    if paths!=expected: raise ValueError(dict(missing=sorted(expected-paths),unexpected=sorted(paths-expected)))
    index={}
    objects={}
    for rel in sorted(paths):
        path=root/rel
        if not path.is_file() or path.is_symlink(): raise ValueError(rel)
        h=digest(path)
        objects[h]=path
        index[f"experiments/{GROUP}/.runs/evidence/{rel}"]=dict(group=GROUP,private=False,oid=h,sha256=h,bytes=path.stat().st_size)
    with destination.open("xb") as stream,gzip.GzipFile(filename="",fileobj=stream,mode="wb",mtime=0,compresslevel=5) as gz:
        with tarfile.open(fileobj=gz,mode="w",format=tarfile.USTAR_FORMAT) as tar:
            for h,path in sorted(objects.items()):
                entry=tarfile.TarInfo("objects/"+h)
                entry.size=path.stat().st_size
                with path.open("rb") as source:
                    tar.addfile(entry,source)
    doc=dict(release="https://github.com/ilbertt/reflex/releases/download/native-modality-v8-evidence",
             assets={GROUP:dict(name=destination.name,sha256=digest(destination))},paths=index)
    manifest.write_text(json.dumps(doc,indent=2,sort_keys=True)+"\n")
    print(len(paths),"files,",destination.stat().st_size,"bytes, SHA-256",digest(destination))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("data","archive","manifest"):p.add_argument("--"+key,type=Path,required=True)
    a=p.parse_args()
    pack(a.data,a.archive,a.manifest)
