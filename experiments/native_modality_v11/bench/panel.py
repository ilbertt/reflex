"""Verification-only independent goals. The guest never receives this module or its targets."""
from pathlib import Path
from experiments.native_modality_v10.learn.corpus import make_program

MIN,MAX=-(1<<31),(1<<31)-1
# No held prompt is used to fit, distill or select a numerical readout.
GOALS=[
 ("remaining","Take the first meter reading away from the second one.", "Y X -"),
 ("upper","I want a two-input instrument that displays whichever channel is higher.", "X Y < Y X ?"),
 ("credit","Keep my balance from the preceding transaction and credit the new x.", "LAST X +"),
 ("positive-energy","In this list only positive readings contribute. Add their squared magnitudes.", "ACC 0 X < X 0 ? 0 X < X 0 ? * +"),
 ("capped-calibration","Calibrate x with a gain of two and an offset of 3, but never report more than y.", "X A * B + Y < X A * B + Y ?"),
 ("net-pair","Add the readings, then deduct the single fixed fee of 7.", "X Y + A -"),
 ("extra-y","Start with the product of the pair. Credit the second input once more.", "X Y * Y +"),
 ("tally","Count how many list items are over 4. Count entries, not their sizes.", "ACC A X < B 0 ? +"),
 ("compound-balance","At each update double the saved answer before adding the incoming x.", "LAST A * X +"),
 ("negative-only","The 24 on the casing is a part number. Sum readings strictly below negative three.", "ACC X A < X 0 ? +"),
 ("discount-object","Pass the pair through slot zero and deduct the second reading from its output.", "X Y CALL0 Y -"),
 ("offset-object","My saved utility in slot zero processes both inputs. Raise its answer by 3.", "X Y CALL0 A +"),
 ("agreement","Return 5 on agreement between the two channels and minus one on disagreement.", "X Y = A B ?"),
 ("unspecified","The other formula felt better. Adjust this one for me.", ""),
 ("energy","Total the squared readings across the whole batch.", "ACC X X * +"),
 ("withdraw","Debit the next x from the previously recorded balance.", "LAST X -"),
 ("event-product","On every event credit the product of its two readings to the running result.", "LAST X Y * +"),
 ("square-second","Correction: ignore the first entry. The second entry times itself is the figure I need.", "Y Y *"),
]
CONSTS={4:(2,3),5:(7,0),7:(4,1),8:(2,0),9:(-3,0),11:(3,0),12:(5,-1)}
FOLD={3,7,9,14}
NOVEL={3,4,5,6,7,8,10,16,17}
def cases():
    other=Path(__file__).with_name("external.txt").read_text().splitlines()
    result=[]
    for i,((g,lead,expr),line) in enumerate(zip(GOALS,other,strict=True)):
        index,text=line.split(". ",1);assert int(index)==i+1
        a,b=CONSTS.get(i,(0,0))
        for author,prompt in (("lead",lead),("independent",text)):
            result.append(dict(id=f"{i+1:02d}.{author}",group=g,prompt=prompt,author=author,rows=make_program(expr,a,b) if expr else [],
                               fold=i in FOLD,ambiguous=i==13,held_composition=i in NOVEL,stateful=i in (2,8,15,16),
                               prior_slot0=make_program("X X *",0,0) if i in (10,11) else None,
                               constants=[a,b,0],split="held"))
    return result

def answer(case,x,y,acc,last):
    g=case["group"]
    def checked(v):
        if not MIN<=v<=MAX:raise OverflowError
        return v
    try:
        if g=="remaining":return checked(y-x)
        if g=="upper":return max(x,y)
        if g=="credit":return checked(last+x)
        if g=="positive-energy":return checked(acc+checked(x*x)) if x>0 else acc
        if g=="capped-calibration":return min(y,checked(checked(2*x)+3))
        if g=="net-pair":return checked(checked(x+y)-7)
        if g=="extra-y":return checked(checked(x*y)+y)
        if g=="tally":return checked(acc+int(x>4))
        if g=="compound-balance":return checked(checked(2*last)+x)
        if g=="negative-only":return checked(acc+x) if x< -3 else acc
        if g=="discount-object":return checked(checked(x*x)-y)
        if g=="offset-object":return checked(checked(x*x)+3)
        if g=="agreement":return 5 if x==y else -1
        if g=="unspecified":raise ValueError("no single specified answer")
        if g=="energy":return checked(acc+checked(x*x))
        if g=="withdraw":return checked(last-x)
        if g=="event-product":return checked(last+checked(x*y))
        if g=="square-second":return checked(y*y)
        raise KeyError(g)
    except OverflowError:return None
