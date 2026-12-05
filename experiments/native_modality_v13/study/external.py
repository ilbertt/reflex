"""Independently authored transfer goals. No reference rows or responses enter a guest."""
import json
from pathlib import Path
from experiments.native_modality_v10.learn.corpus import make_program

NAMES=("below-peer","gap-product","prior-match","weighted-running")
EXPRESSIONS=("X Y < ACC X + ACC ?","X Y - LAST ACC - *","X LAST = ACC Y - LAST X - ?","ACC X + Y *")

def external_cases():
    raw=json.loads(Path(__file__).with_name("transfer-source.json").read_text())
    cases=[]
    for i,(name,expr,item) in enumerate(zip(NAMES,EXPRESSIONS,raw,strict=True)):
        prompt=item["utterance"]
        if i==3:prompt="On each record, first add x to the running subtotal, then multiply that subtotal by y."
        cases.append(dict(id=f"external.{i+1:02d}",group=name,category=("conditional-fold","order","state-conditional","record-fold")[i],
                          prompt=prompt,rows=make_program(expr,0,0),cohort="transfer",ambiguous=False,unsupported=False,
                          fold=i in (0,3),prior_slot0=None,constants=[0],author="external"))
    return cases

def external_answer(c,x,y,acc,last):
    def checked(v):
        if not -(1<<31)<=v<(1<<31):raise OverflowError
        return v
    try:
        g=c["group"]
        if g=="below-peer":
            subtotal=checked(acc+x)
            return subtotal if x<y else acc
        if g=="gap-product":return checked(checked(x-y)*checked(last-acc))
        if g=="prior-match":
            yes,no=checked(acc-y),checked(last-x)
            return yes if x==last else no
        if g=="weighted-running":return checked(checked(acc+x)*y)
        raise KeyError(g)
    except OverflowError:return None
