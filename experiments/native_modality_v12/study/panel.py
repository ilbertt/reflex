"""Frozen offline test cases and mathematical behavior. No code in this file enters the guest."""
from pathlib import Path
from experiments.native_modality_v10.learn.corpus import make_program

LO,HI=-(1<<31),(1<<31)-1
# ref expressions are for the post-hoc coverage/leakage audit, never synthesis or question selection.
GOALS=[
 ("invoice","What is the combined amount on these two signed invoice lines?","X Y +","familiar"),
 ("state-product","Each delivery scales the figure left on the display by the first quantity received.","LAST X *","familiar-state"),
 ("second-offset","Advance the second counter by 6 ticks. The first counter is just telemetry.","Y A +","operand"),
 ("inner-fee","Take 2 off the second figure first. Subtract that adjusted figure from the first. Reject any overflowing step.","X Y A - -","order"),
 ("outer-fee","Subtract the second figure from the first before crediting 2. Reject any overflowing step.","X Y - A +","order"),
 ("qualifying-reading","Show the first reading when it reaches or exceeds the second; otherwise display zero.","X Y < 0 X ?","equality"),
 ("matching-total","Total just the entries equal to 3 in the batch; add their values, not their count.","ACC X A = X 0 ? +","fold"),
 ("reversing-fold","Start with zero. For each successive reading replace the total by that reading minus the old total.","X ACC -","fold"),
 ("new-minus-old","Report the second sensor's reading less the answer saved from the previous event.","Y LAST -","state"),
 ("retain-on-zero","On a zero first reading keep the saved display. Otherwise show the new second reading.","X 0 = LAST Y ?","state-condition"),
 ("unsigned-order","Compare their 32-bit patterns as unsigned. Return the winning larger pattern in its usual signed display.","UNSIGNED","unsigned"),
 ("linked-factor","Feed the second reading to the square object already in slot zero, then multiply what comes back by the first.","X Y 0 CALL0 *","linked"),
 ("linked-state","Use the saved square in slot zero on x. Credit its return to the result from last time.","LAST X 0 CALL0 +","linked-state"),
 ("double-second","Double the second channel first. Then add the first, with checked signed arithmetic at each step.","Y A * X +","operand-order"),
 ("fraction","I need the exact rational number one half above x. Keep the fractional part.","","unsupported"),
 ("unclear","Make the readout suit the way I like to work.","","ambiguous"),
]
CONSTANTS={2:6,3:2,4:2,6:3,13:2}

def unsigned_rows():
    # x, y, zero, sign tests, ordinary signed max, cross-sign selection.
    return [[1,0,0,0],[2,0,0,0],[5,0,0,0],[9,0,2,0],[9,1,2,0],[9,0,1,0],
            [11,5,1,0],[11,4,6,0],[11,4,1,6],[11,3,7,8]]

def cases():
    other=Path(__file__).with_name("second.txt").read_text().splitlines();result=[]
    for i,((name,first,expr,category),second) in enumerate(zip(GOALS,other,strict=True)):
        n,phrase=second.split(". ",1);assert int(n)==i+1
        target=unsigned_rows() if expr=="UNSIGNED" else make_program(expr,CONSTANTS.get(i,0),0) if expr else []
        for author,text in (("primary",first),("independent",phrase)):
            result.append(dict(group=name,id=f"{i+1:02d}.{author}",prompt=text,category=category,
                               author=author,rows=target,fold=category=="fold",ambiguous=not expr,
                               unsupported=category=="unsupported",familiar=i<2,constants=[CONSTANTS.get(i,0),0],
                               prior_slot0=make_program("X X *",0,0) if category.startswith("linked") else None))
    return result

def ck(val):
    if val<LO or val>HI:raise OverflowError
    return val

def answer(c,x,y,acc,last):
    g=c["group"]
    try:
        if g=="invoice":return ck(x+y)
        if g=="state-product":return ck(last*x)
        if g=="second-offset":return ck(y+6)
        if g=="inner-fee":return ck(x-ck(y-2))
        if g=="outer-fee":return ck(ck(x-y)+2)
        if g=="qualifying-reading":return x if x>=y else 0
        if g=="matching-total":return ck(acc+3) if x==3 else acc
        if g=="reversing-fold":return ck(x-acc)
        if g=="new-minus-old":return ck(y-last)
        if g=="retain-on-zero":return last if x==0 else y
        if g=="unsigned-order":return x if (x%2**32)>=(y%2**32) else y
        if g=="linked-factor":return ck(x*ck(y*y))
        if g=="linked-state":return ck(last+ck(x*x))
        if g=="double-second":return ck(ck(2*y)+x)
        if g in ("fraction","unclear"):raise ValueError("no expressible typed answer")
        raise KeyError(g)
    except OverflowError:return None
