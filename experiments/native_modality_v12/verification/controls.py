"""Mechanism checks using independently proposed overflow, eager selection and state controls."""
from experiments.native_modality_v10.learn.corpus import make_program as make
from experiments.native_modality_v10.learn.oracle import value
from experiments.native_modality_v11.study.oracle import candidate_answer
from .symbolic import key,solve,alternatives

def run():
    x=make("X",0,0); square=make("X X *",0,0)
    reordered=make("X Y + Y -",0,0); eager=make("X 0 = X X * A ?",7,0)
    constant=make("A",7,0); fold=make("ACC X +",0,0)
    assert value(reordered,2**31-1,1,0,0) is None and value(x,2**31-1,1,0,0)==2**31-1
    assert value(square,65536,0,0,0) is None and value(x,65536,0,0,0)==65536
    assert value(eager,65536,0,0,0) is None and value(constant,65536,0,0,0)==7
    assert candidate_answer(fold,(1,0,0,0,1,2))==(0,3) and candidate_answer(x,(1,0,0,0,1,2))==(0,2)
    assert solve((key(x),),key(make("X 0 +",0,0)))["status"]=="unsat"
    assert solve((key(x),key(make("X 0 +",0,0))),key(reordered))["status"]=="sat"
    nested=make("X Y A - -",2,0)
    mutant=next(r for op,r in alternatives(nested,None) if op=="regroup_right")
    assert solve((key(nested),),mutant)["status"]=="sat"
    for a in range(-4,5):
        for b in range(-4,5):
            assert value(nested,a,b,0,0)==value(mutant,a,b,0,0)
    print("Verified eager overflow, operation order, two-step accumulation and universal identity controls.")

if __name__=="__main__":run()
