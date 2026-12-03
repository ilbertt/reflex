"""Pack only the published experiment files, in the existing content-addressed release format."""
import argparse
import gzip
import json
from pathlib import Path
import tarfile

from experiments.native_modality_v6.infra.evidence import digest

GROUP = "native_modality_v7"
HERE = Path(__file__).resolve().parent


def expected():
    files = set("""feedback.json.gz five-seconds.json guest-lifecycle.json remote.json v6-diagnosis.json
        short-change.json guest/guest.json guest/reflex-v7.elf host/cold.json host/policy.bin""".split())
    def add(prefix,names):
        files.update(prefix + "/" + n for n in names.split())
    for host,canonical in (("host","bench-canonical"),("host-pilot","bench")):
        for folder in (canonical,"bench-independent"):
            add(host+"/"+folder,"summary.json trials.json.gz")
        for folder in ("demo-canonical","demo-independent"):
            add(host+"/"+folder,"demo-summary.json demo.json.gz")
        add(host+"/probe","probe-summary.json probe.json.gz")
    add("learning","corpus.json.gz demo.json pair-canonical.json pair-independent.json summary.json")
    add("learning/shape","corpus.json.gz summary.json")
    add("learning/temporal","fresh.json.gz range-training.json.gz summary.json")
    for intervention in ("batch","deadline","events","gate","meaning","preferred","threshold","values"):
        files.add(f"learning/temporal/intervention-{intervention}.json.gz")
    add("edits","corpus.json.gz guest.json.gz summary.json")
    for mode in ("native","typed","assembly"):
        add("learning/shape/"+mode,"adapter.safetensors codec.json records.json.gz")
        for seed in (42,91,137):
            add(f"learning/{mode}-{seed}","adapter.safetensors codec.json fit.json test.json.gz validation.json.gz")
    for seed in (42,91,137):
        for mode in ("original","range","relational"):
            files.add(f"learning/temporal/{mode}-{seed}.json.gz")
            if mode != "original":
                files.add(f"learning/temporal/{mode}-{seed}.safetensors")
        files.add(f"edits/editor-{seed}/editor.safetensors")
        for mode in ("editor","whole"):
            files.add(f"edits/{mode}-{seed}.json.gz")
    return files


def pack(root, dest, manifest_path):
    actual={p.relative_to(root).as_posix() for p in root.rglob("*") if not p.is_dir() or p.is_symlink()}
    allow=expected()
    if actual!=allow:
        raise ValueError(dict(missing=sorted(allow-actual),unexpected=sorted(actual-allow)))
    index={}
    objects={}
    for rel in sorted(actual):
        path=root/rel
        if not path.is_file() or path.is_symlink():
            raise ValueError(rel)
        oid=digest(path)
        objects[oid]=path
        index[f"experiments/{GROUP}/.runs/evidence/{rel}"]=dict(group=GROUP,private=False,oid=oid,sha256=oid,bytes=path.stat().st_size)
    with dest.open("xb") as out,gzip.GzipFile(filename="",fileobj=out,mode="wb",mtime=0,compresslevel=5) as gz:
        with tarfile.open(fileobj=gz,mode="w",format=tarfile.USTAR_FORMAT) as tar:
            for oid,path in sorted(objects.items()):
                entry=tarfile.TarInfo("objects/"+oid)
                entry.size=path.stat().st_size
                with path.open("rb") as source:
                    tar.addfile(entry,source)
    doc=dict(release="https://github.com/ilbertt/reflex/releases/download/native-modality-v7-evidence",
             assets={GROUP:dict(name=dest.name,sha256=digest(dest))},paths=index)
    manifest_path.write_text(json.dumps(doc,indent=2,sort_keys=True)+"\n")
    print(len(index),"paths;",len(objects),"objects;",dest.stat().st_size,"archive bytes;",digest(dest))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--archive",type=Path,required=True)
    p.add_argument("--manifest",type=Path,required=True)
    a=p.parse_args()
    pack(a.data,a.archive,a.manifest)
