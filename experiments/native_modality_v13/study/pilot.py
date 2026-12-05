"""Check whether cold boot and the source-reviewed supplemental arm changed earlier core dispositions."""
import argparse
from pathlib import Path
from experiments.native_modality_v11.study.experiment import read,write

def comparison(pilot,final):
    rows=[]
    for f in sorted(pilot.glob("exec-*/*.json.gz")):
        old=read(f);new=read(final/f.parent.name/f.name)
        assert not old.get("cold_boot") and new["cold_boot"]
        keys=("selected","questions","candidates","waves")
        changes=[k for k in keys if old.get("tx",{}).get(k)!=new.get("tx",{}).get(k)]
        rows.append(dict(id=old["id"],arm=old["arm"],changed=changes,semantically_identical=not changes,
                         old_image=old["image_sha256"],new_image=new["image_sha256"],
                         pilot_s=old.get("tx",{}).get("seconds"),cold_s=new.get("tx",{}).get("seconds")))
    return dict(n=len(rows),same=sum(r["semantically_identical"] for r in rows),records=rows)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("pilot","final"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();d=comparison(a.pilot,a.final);write(a.final/"warm-pilot-comparison.json.gz",d);print(d["n"],d["same"])
