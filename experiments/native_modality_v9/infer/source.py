"""Integrity-checked public retrieval of original instruction-model tensors and tokenizer."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

MODELS = {
    "smol": ("HuggingFaceTB/SmolLM2-135M-Instruct", "12fd25f77366fa6b3b4b768ec3050bf629380bac"),
    "qwen": ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775"),
}
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def restore(model,dest):
    name,rev=MODELS[model]
    expected=json.loads(Path(__file__).with_name("source-hashes.json").read_text())[model]
    dest.mkdir(parents=True,exist_ok=True)
    for filename,digest in expected.items():
        path=dest/filename
        if not path.exists():
            with tempfile.NamedTemporaryFile(dir=dest) as tmp:
                subprocess.run(["curl","-fsSL","--retry","3","--proto","=https","--proto-redir","=https",
                                f"https://huggingface.co/{name}/resolve/{rev}/{filename}","-o",tmp.name],check=True)
                if sha(Path(tmp.name))!=digest:raise ValueError((filename,"digest mismatch"))
                import os
                os.link(tmp.name,path)
        if sha(path)!=digest: raise ValueError(f"{path} differs")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",choices=MODELS);p.add_argument("dest",type=Path)
    a=p.parse_args();restore(a.model,a.dest)
