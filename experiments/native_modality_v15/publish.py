"""Audit live receipts, measure end-to-end costs and encode unmodified QMP pixels."""
import argparse
import gzip
import json
from pathlib import Path
import statistics
import subprocess
import tempfile

def encode(frames,out):
    files=sorted(frames.glob("*.ppm"))
    assert len(files)>25
    # Compress long boot waits, retain real ordering, allow time to read results.
    with tempfile.TemporaryDirectory() as work:
        script=Path(work)/'frames.txt'
        lines=[]
        for i,file in enumerate(files):
            assert file.stem.isdigit() and "'" not in str(file.resolve())
            seconds=(int(files[i+1].stem)-int(file.stem))/1e9 if i+1<len(files) else 2
            lines.extend([f"file '{file.resolve()}'", f"duration {min(2,max(.10,seconds)):.4f}"])
        script.write_text("\n".join(lines+[lines[-2]])+"\n")
        subprocess.run(["ffmpeg","-v","error","-y","-f","concat","-safe","0","-i",script,
                        "-vf","fps=15","-c:v","libx264","-crf","14","-pix_fmt","yuv420p",
                        "-movflags","+faststart",out],check=True)
    return len(files)

def main(root,out):
    out.mkdir(exist_ok=True,parents=True)
    def load(f):
        return json.loads((root/f).read_bytes())
    product=load("demos/product.json")
    metrics=dict(study=load("study/metrics.json"),product=product,images=load("images.json"),
                 layout=load("layout.json"),safety=load("safety.json"))
    for test in ("fixture","protection"):
        checks=load(test+".json")["checks"]
        assert checks and all(c["passed"] for c in checks)
        metrics[test]=len(checks)
    for name in ("garden","expenses"):
        product[name]["captured_frames"]=encode(root/"frames"/name,out/(name+".mp4"))
        for ppm in sorted((root/"demos").glob(name+"-*.ppm")):
            subprocess.run(["ffmpeg","-v","error","-y","-i",ppm,out/(ppm.stem+".png")],check=True)
    def samples(arm):
        with gzip.open(root/f"study/{arm}.json.gz") as f:
            trace=json.load(f)
        groups={"plan_to_first_proposal_ms":[],"score_roundtrip_ms":[]}
        for i,r in enumerate(trace):
            if r["direction"]!="human":continue
            if r["line"].startswith("/plan "): tag,key="PROPOSE ","plan_to_first_proposal_ms"
            elif r["line"].startswith("/score "): tag,key="OUT15 ","score_roundtrip_ms"
            else:continue
            for line in trace[i+1:]:
                if line["direction"]!="guest":break
                if line["line"].startswith(tag):
                    groups[key].append((line["ns"]-r["ns"])/1e6)
                    break
        return {k:dict(n=len(v),median=statistics.median(v)) for k,v in groups.items()}
    metrics["latency"]={arm:samples(arm) for arm in ("fresh","memory","interactive_det")}
    (out/"metrics.json").write_text(json.dumps(metrics,indent=2,sort_keys=True)+"\n")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    main(**vars(p.parse_args()))
