"""Actual CPU, transactional arithmetic and event conformance. Fixture cases never score model quality."""
import argparse
import json
from pathlib import Path
from .transport import Terminal


def values(lines,prefix):
    return [int(x) for x in next(l for l in lines if l.startswith(prefix+" ")).split()[1:]]


def verify(image,fixture=False):
    with Terminal(image) as device:
        observed=device.request("/inspect")
        mem=values(observed,"MEMORY")
        assert mem[:8]==[64,9,11,1,9,15,0,0],mem
        assert values(observed,"STORAGE")[1:5]==[0,0,0,0]
        pages=values(observed,"PAGES")
        assert pages[1:]==[2,0,1,1,9,9,9,11],pages
        checks=device.request("/test")
        assert values(checks,"WORKSPACE_PROTECTION")==[7,7,7,5],checks
        assert values(checks,"TEST")==[7,5,5,5,5,7,21,3,6,2,9]
        passed,total=values(checks,"WORKSPACE_CHECK")
        assert passed==total and total>=236,checks
        assert values(device.request("/run -3 8"),"RESULT")[0]==4
        assert values(device.request("x"*1025),"DONE")[0]==1
        assert values(device.request("/use 4"),"DONE")[0]==4
        assert values(device.request("/fold 2147483648"),"DONE")[0]==1
        if fixture:
            def ask(s):return device.request(s)
            first=ask("fixture-add")
            assert values(first,"INSTALL")==[0,0,1]
            assert values(ask("/run -12 7"),"RESULT")[3]==-5
            assert values(ask("fixture-add"),"ROUTE")==[0]
            assert values(ask("/run 2147483647 1"),"RESULT")[0]==6
            assert values(ask("/inspect"),"STATE")[2]==-5
            assert values(ask("fixture-memory"),"INSTALL")==[0,0,2]
            assert values(ask("/run 9 123"),"RESULT")[3]==4
            ask("/after 20 3 999")
            assert values([device.wait_event()],"EVENT")[:4]==[0,0,2,7]
            ask("/after 500 1 4")
            assert values(ask("fixture-add"),"INSTALL")==[0,0,3]
            assert values([device.wait_event()],"EVENT")[:3]==[2,0,2]
            ask("/use 2");ask("fixture-accumulate")
            assert values(ask("/fold -3 7 11 9"),"RESULT")[3]==24
            assert values(ask("/fold 2147483647 1"),"RESULT")[0]==6
            ask("fixture-memory")
            assert values(ask("/run 0 0"),"RESULT")[3]==24
            ask("/test")
            assert values(ask("/run 3 9"),"RESULT")[3]==27
            ask("/reset")
            assert values(ask("/inspect"),"STORAGE")[1:5]==[0,0,0,0]
        return dict(image=image.name,fixture=fixture,boot_ms=device.boot_ns/1e6,
                    tsc_per_ms=device.cycles_per_ms,memory=mem,pages=pages,
                    checks=passed,n_checks=total,protection=values(checks,"TEST"),
                    workspace_protection=values(checks,"WORKSPACE_PROTECTION"),
                    transcript=device.transcript)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image",required=True,type=Path);p.add_argument("--fixture",action="store_true")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();r=verify(a.image,a.fixture);a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(r,sort_keys=True,indent=2)+"\n")
    print("Verified",r["checks"],"workspace decisions, W^X, CPL3 fault and timeout recovery",r["workspace_protection"])
