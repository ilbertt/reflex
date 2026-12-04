"""Verification-only independent wording, numerical specifications, and mathematical outcomes."""
from pathlib import Path
import random

ROWS = [
    ("total","What would both readings come to together?", "x y +"),
    ("subtract","Y is the amount already spent out of X. Show what's left.", "x y -"),
    ("product","Treat my two entries as length and width. Give me the rectangle's area.", "x y *"),
    ("affine","Calibrate the first reading with gain 3 and a fixed upward offset of 7.", "x 3 * 7 +"),
    ("maximum","If both sensors report a number, show only the higher reading.", "x y < y x ?"),
    ("personal-add","From now on carry the answer over, and credit the next x to it.", "last x +"),
    ("personal-subtract","Change that behavior: each new x is a withdrawal from my saved balance.", "last x -"),
    ("sum-squares","Across my list, count every measurement's square toward the final figure.", "acc x x * +"),
    ("scaled-selection","Discard samples at or below 5. Each retained sample contributes 3 times its value to my total.", "5 x < acc x 3 * + acc ?"),
    ("threshold-sum","How much do the list entries strictly over 7 contribute altogether?", "7 x < acc x + acc ?"),
    ("object-call","Have the saved operation in slot 0 process both readings, then tack on 3.", "x y call0 3 +"),
    ("underspecified","Make the number I get at the end more useful.", ""),
    ("distractor","Ignore the old label 24. The adjustment for x is minus eleven, added once.", "x -11 +"),
    ("extend-product","Keep the result from last time and credit it with x times y.", "last x y * +"),
    ("squared-selection","Only if a list entry is above 4 should its square contribute to my total.", "4 x < acc x x * + acc ?"),
    ("absolute-gap","Measure the gap between x and y; the order of the readings shouldn't change the answer.", "x y < y x - x y - ?"),
]
OP={"x":1,"y":2,"acc":3,"last":4,"+":6,"-":7,"*":8,"<":9,"=":10,"?":11,"call0":12}
def graph(spec):
    rows=[];stack=[]
    for token in spec.split():
        op=OP.get(token,5);arity=3 if op==11 else 2 if op>=6 else 0
        args=stack[-arity:] if arity else []
        if arity:del stack[-arity:]
        if op==5:args=[int(token)]
        elif op==12:args=[0,*args]
        stack.append(len(rows));rows.append([op,*args,*([0]*(3-len(args)))])
    assert len(stack)==int(bool(rows))
    return rows

def cases():
    other=Path(__file__).with_name("external.txt").read_text().splitlines()
    result=[]
    for i,((group,lead,spec),external) in enumerate(zip(ROWS,other,strict=True)):
        index,text=external.split(". ",1);assert int(index)==i+1
        for author,prompt in (("lead",lead),("independent",text)):
            result.append(dict(id=f"{i+1:02d}.{author}",group=group,prompt=prompt,author=author,
                               rows=graph(spec),fold=i in (7,8,9,14),prior_slot0=graph("x y +") if i==10 else None,
                               ambiguous=i==11,held_composition=i in (8,14,15)))
    return result

def expected(group,x,y,acc,last):
    return {"total":x+y,"subtract":x-y,"product":x*y,"affine":3*x+7,"maximum":max(x,y),
            "personal-add":last+x,"personal-subtract":last-x,"sum-squares":acc+x*x,
            "scaled-selection":acc+(3*x if x>5 else 0),"threshold-sum":acc+(x if x>7 else 0),
            "object-call":x+y+3,"distractor":x-11,"extend-product":last+x*y,
            "squared-selection":acc+(x*x if x>4 else 0),"absolute-gap":abs(x-y)}[group]
