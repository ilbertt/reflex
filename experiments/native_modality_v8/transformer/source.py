"""Restore public MIT-labelled weights and the matching 512-piece tokenizer."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import tempfile

REV = "0bd21da7698eaf29a0d7de3992de8a46ef624add"
BASE = f"https://huggingface.co/karpathy/tinyllamas/resolve/{REV}/stories260K"
FILES = {"stories260K.bin":"b0a507e7ad0f626624f17112325e66691f9076d622e1d3274d103d00299f2696",
         "tok512.bin":"037cb335abb25d1fa9e8ecae30ed2a3a8ace9302862ebcdc05d51a6bbb10c312"}


def restore(directory):
    directory.mkdir(parents=True,exist_ok=True)
    for name,expected in FILES.items():
        path=directory/name
        if not path.exists():
            with tempfile.NamedTemporaryFile(dir=directory) as tmp:
                subprocess.run(["curl","--fail","--silent","--show-error","--location","--retry","3","--proto","=https",
                                "--proto-redir","=https",f"{BASE}/{name}","-o",tmp.name],check=True)
                payload=Path(tmp.name).read_bytes()
                if hashlib.sha256(payload).hexdigest()!=expected:
                    raise ValueError(f"{name} download digest mismatch")
                path.write_bytes(payload)
        if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            raise ValueError(f"{name} local digest mismatch")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    restore(p.parse_args().directory)
