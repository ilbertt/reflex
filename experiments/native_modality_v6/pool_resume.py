"""Trusted restart path for saved policy and pending buffers. No learned component is imported."""
import plistlib
import sys
import time
from pathlib import Path
from .pool import RealPool,Job
from .schedule_abi import PolicyDevice,E

def resume(folder):
    dev=PolicyDevice.load((folder/"policy.bin").read_bytes())
    pending=plistlib.loads((folder/"pending.bin").read_bytes())
    pool=RealPool(dev.catalog(),1,policy_path=folder/"policy.bin")
    try:
        for r in pending:
            pool.submit(Job(r["id"],r["kind"],r["priority"],r["program"],r["payload"],r["deadline"]))
            pool.dispatch(E.ARRIVAL)
        end=time.monotonic()+1.
        while time.monotonic()<end:
            for ev,j in pool.sample():pool.dispatch(ev,j)
            pool.dispatch(E.RESOURCE)
            pool.dispatch(E.TIMER)
            if all(j.state=="done" for j in pool.jobs.values()):break
            time.sleep(.001)
        return dict(outputs=[j.output for j in pool.jobs.values()],ids=list(pool.jobs),
                    status=[j.state for j in pool.jobs.values()],events=pool.events,
                    neural=sorted(k for k in ("torch","transformers","safetensors") if k in sys.modules))
    finally:pool.close()

if __name__=="__main__":
    sys.stdout.buffer.write(plistlib.dumps(resume(Path(sys.argv[1])),fmt=plistlib.FMT_BINARY))
