"""Check CPU protection, watchdog recovery and an in-flight neural change using only UART."""
import argparse
import json
from pathlib import Path
import time

from .transport import Terminal

CANONICAL = ("Run interactive jobs immediately and first. Batch remaining jobs for at least 20 ms "
             "when interactive work is idle. Override every delay at a maximum age of 5000 ms. "
             "Wake on arrivals, timers, completions, resource changes and worker failure.")


def row(lines,name):
    return [int(n,0) for n in next(s for s in lines if s.startswith(name+" ")).split()[1:]]


def verify(image):
    with Terminal(image) as terminal:
        boot=terminal.boot_ns
        initial_tests=row(terminal.request("/test"),"TEST")
        assert initial_tests==[7,5,5,21,7,3,2,5,1,2,1,1,0,1,6],initial_tests
        first=terminal.request(CANONICAL)
        assert row(first,"DONE")==[0,1,1] and row(first,"ACTION")==[0,0,0,5000],first
        # The inspection and the fixed finite watchdog fixture run while the image job is deferred.
        # Neither operation re-enters inference nor starts another application/capability.
        installed_tests=row(terminal.request("/test"),"TEST")
        assert installed_tests==[7,5,5,21,7,3,2,5,1,2,4,1,0,1,6],installed_tests
        edit=terminal.request("Set the maximum wait to 573 ms.")
        assert row(edit,"DONE")==[0,2,2]
        assert [row([s],"PACKET") for s in edit if s.startswith("PACKET ")]==[[8,1],[9,11,573],[10]]
        sampled_age=row(edit,"FIELDS")[6]
        assert sampled_age>0
        decision=row(edit,"ACTION")
        if sampled_age<573:
            assert decision==[0,0,0,573],decision
            event=row([terminal.wait_event()],"EVENT")
            assert event[:8]==[2,1,573,1,0,0,-1,2],event
        else:
            assert decision==[1,0,0,-1],decision
            event=None
        memory=row(terminal.request("/inspect"),"MEMORY")
        assert memory[:7]==[9,11,1,5,15,3,0]
        # An overlong human input must never be treated as a truncated executable request.
        refused=terminal.request("x"*1025)
        assert row(refused,"DONE")==[1,2,2]
        again=terminal.request("/event")
        assert row(again,"ACTION")==[0,0,0,573]
        assert row([terminal.wait_event()],"EVENT")[2:8]==[573,1,0,0,-1,2]
        return dict(image=image.name,boot_ns=boot,tsc_per_ms=terminal.cycles_per_ms,
                    memory=memory,before=initial_tests,installed=installed_tests,in_flight_age_ms=sampled_age,
                    first_callback=event,unchanged_after_input_refusal=True,transcript=terminal.transcript,
                    qemu_args=[Path(s).name if s==str(image.resolve()) or i==0 else s for i,s in enumerate(terminal.command)])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image",type=Path,required=True)
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    evidence=verify(a.image)
    if a.out:
        a.out.write_text(json.dumps(evidence,indent=2,sort_keys=True)+"\n")
    print("Verified protected inference pages, code transitions, ring-3 deadline/fault recovery, bounded input and a live neural revision.")
