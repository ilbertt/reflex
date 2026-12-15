"""Numerical equivalence checks only. Layouts never count as new tasks."""
from reflex.graph import _ROLES


def relabel(actions):
    """Permute local producer handles and global control names, fixing entries."""
    out=[]
    for row in actions:
        dst=list(row)
        for i,role in enumerate(_ROLES[row[0]],1):
            if role in "DVSR":
                dst[i]=31-row[i]
            elif role in "FL" and row[i]:
                dst[i]=32-row[i]
        out.append(dst)
    return out


def commute(actions):
    """Swap already materialized operands of add, multiply and equality only."""
    out=[list(r) for r in actions]
    for r in out:
        if r[0] in (6,8,10):
            r[2],r[3]=r[3],r[2]
    return out
