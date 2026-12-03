"""Audit long-mode paging, CPL3 fault recovery, objective-independent compiler and transaction fixtures."""
import argparse
import json
from pathlib import Path
from .transport import Terminal


def values(lines,prefix):
    return [int(field,0) for field in next(line for line in lines if line.startswith(prefix+" ")).split()[1:]]


def verify(image,fixture=False):
    with Terminal(image) as device:
        mem=values(device.request("/inspect"),"MEMORY")
        assert mem[:6]==[64,9,11,1,5,15] and mem[7]==0 and mem[-1]==1,mem
        protection=device.request("/test")
        assert values(protection,"TEST")==[7,5,5,5,5,7,21,3,6,2,5]
        assert values(protection,"RESTORED")==[1]
        cases=device.request("/check")
        block=values(cases,"BLOCK_CHECK")
        assert block==[32,12096,12096,0,1],block
        transactions=values(cases,"TRANSACTION_CHECK")
        assert transactions==[13,13],transactions
        assert values(device.request("/probe 2 2 0 1"),"ACTION")==[0,0,0,-1]
        assert values(device.request("x"*1025),"DONE")[:2]==[1,0]
        if fixture:
            assert values(device.request("/fixture 1"),"STATE")==[1,31,1,20,80,10,4]
            assert values(device.request("/probe 2 11 20 1"),"ACTION")==[0,0,0,80]
            assert values(device.request("/predicate good"),"PREDCOMMIT")==[0,1,4]
            for age in (10,11,12):
                assert values(device.request(f"/check 2 11 {age} 1"),"PREDICATE")==[int(age>=11)]
            for text,status,n in (("bad-edge",4,4),("bad-type",3,4),("over-quota",5,13)):
                assert values(device.request("/predicate "+text),"PREDCOMMIT")==[status,1,n]
                assert values(device.request("/check 2 11 11 1"),"PREDICATE")==[1]
            assert values(device.request("/probe 2 11 20 1"),"ACTION")==[0,0,0,80]
        else:
            assert values(device.request("/fixture 1"),"DONE")[:2]==[1,0]
        return dict(image=image.name,boot_ns=device.boot_ns,tsc_per_ms=device.cycles_per_ms,
                    memory=mem,block=block,transactions=transactions,protection=values(protection,"TEST"),
                    protected_prior_restored=True,predicate_fixture=fixture,standalone_inference_test=False,
                    transcript=device.transcript)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--fixture",action="store_true")
    args=p.parse_args()
    result=verify(args.image,args.fixture)
    args.out.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
    print("CPL3",result["block"],result["transactions"],result["protection"])
