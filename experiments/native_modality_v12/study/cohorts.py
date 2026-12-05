from pathlib import Path
from .panel import cases

def all_cases():
    panel=[dict(c,cohort="primary") for c in cases()]
    values=Path(__file__).with_name("transfer.txt").read_text().splitlines()
    for i,(group,text) in enumerate(zip((1,4,6,8,12,14),values,strict=True),start=1):
        n,prompt=text.split(". ",1);assert int(n)==i
        original=panel[2*(group-1)]
        panel.append(dict(original,id=f"{group:02d}.external",author="external",prompt=prompt,cohort="transfer"))
    return panel
