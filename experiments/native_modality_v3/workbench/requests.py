"""Fixed ordinary-language workbench requests. Existing task laws only score results after generation."""
import argparse
import hashlib
import json
from pathlib import Path

PROBES=(
    ("wb.user.calculator","wb.calculator.product.0",
     "Give me a pocket multiplier. I change the two input numbers, A and B, and I want their product on the first pixel. Keep the latest result at arena byte 16."),
    ("wb.user.drawing","wb.drawing.paint.0",
     "I want to sketch persistent one-pixel marks. While I hold Action, paint under the pointer using the ink color in A. Moving the pointer or letting go must leave my old marks alone."),
    ("wb.user.files","wb.files.rename.1",
     "Make a four-slot notebook in my private volume at arena byte 256. Each slot contains a one-word name and one-word contents. Pick the slot by the pointer index modulo four. Action saves A as its name and B as its contents. Left renames the selected slot to A without changing its contents. List the four names in order across the first row and copy the selected contents to arena byte 32."),
)
# One input-device contract independent of the requested application and its hidden verification.
DEVICE=" A and B are u32 inputs at bytes 0 and 4. The pointer's linear pixel index is at byte 8. Left=1, Right=2, Up=4, Down=8, Action=16. Use wrapping arithmetic; present each frame and preserve unrelated memory and pixels."

def build(source,out):
    base=[json.loads(line) for line in source.read_text().splitlines() if line.strip()]
    mapping={r["id"]:r for r in base}
    prompts={r["prompt"] for r in base}
    extra=[]
    for ident,ref,request in PROBES:
        prompt=request+DEVICE
        if prompt in prompts or ident in mapping:raise ValueError("fixed supplementary case collides")
        extra.append(dict(mapping[ref],id=ident,prompt=prompt,split="fresh_wording",cohort="workbench_wording",
                          verification_reference=ref))
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("w") as f:
        for r in base+extra:print(json.dumps(r,separators=(",",":")),file=f)
    print("Fixed supplementary requests:",[r["id"] for r in extra])

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--corpus",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();build(a.corpus,a.out)
