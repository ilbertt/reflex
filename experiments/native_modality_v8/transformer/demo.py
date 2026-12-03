"""Fresh transformer edit with host network and inference disabled by the transport guard."""
import argparse
import json
from pathlib import Path
from ..demo import INITIAL,disconnection_guard,nums,write_cast
from ..machine.transport import Terminal


def run(image,out):
    launches=disconnection_guard(image)
    with Terminal(image) as device:
        before=device.request(INITIAL)
        assert nums(before,"ACTION")==[[0,0,0,5000]]
        text="Now set maximum waiting age to 73 ms"
        after=device.request("/transform "+text)
        edit=nums(after,"PACKET")
        assert edit==[[8,1],[9,11,73],[10]]
        obs=nums(after,"FIELDS")[0]
        if obs[6]>=73:
            assert nums(after,"ACTION")==[[1,0,0,-1]]
            device.request("/event")
        event=nums([device.wait_event()],"EVENT")[0]
        assert event[0]==2 and event[2:8]==[73,1,0,0,-1,2]
        mem=nums(device.request("/inspect"),"MEMORY")[0]
        rec=dict(prompt=text,edits=edit,model_calls=event[7],original_requested_age=5000,
                 revised_requested_age=73,age_at_change=obs[6],event=event,memory=mem,
                 cycles_per_ms=device.cycles_per_ms,launches=launches,transcript=device.transcript)
    out.mkdir(parents=True,exist_ok=True)
    (out/"transformer-live.json").write_text(json.dumps(rec,indent=2,sort_keys=True)+"\n")
    write_cast(out/"transformer-live.cast",rec["transcript"])
    print("Pretrained guest transformer emitted",edit,"and the guest released the job at age 73 ms.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    run(a.image,a.out)
