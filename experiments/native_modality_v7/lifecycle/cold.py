"""Reopen a four-output policy in a fresh process and wake a real worker without neural libraries."""
import argparse
import json
from pathlib import Path
import sys
from .device import LifecycleDevice
from .probe import drive
from .runtime import Runtime
from .mechanisms import clock
from .trials import job


def snapshot(pair):
    device = LifecycleDevice()
    for label in ("initial","revision"):
        device, _ = device.transaction(pair[label])
        assert device is not None
    image = device.dump()
    assert LifecycleDevice.load(image).dump()==image
    return image


def run(image):
    pool = Runtime(policy_image=image)
    try:
        item=job(17,3,200)
        pool.submit(item,clock())
        pool.dispatch(1)
        armed = item.id in pool.timers.active
        assert drive(pool,lambda:item.state=="done") and item.output==item.expected
        assert armed and any(t["action"]=="expiry" for t in pool.trace)
        assert not {"torch","numpy","safetensors"} & sys.modules.keys()
        return dict(policy_revision=pool.generation,output_verified=True,timer_fired=True,
                    age_at_wake_ms=next(t["fields"][6] for t in pool.trace if t["action"]=="wake_worker"),
                    snapshot_bytes=len(image),model_calls=0)
    finally:
        pool.close()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image",type=Path,required=True)
    p.add_argument("--save-pair",type=Path)
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    if a.save_pair:
        a.image.write_bytes(snapshot(json.loads(a.save_pair.read_text())))
    else:
        observation=run(a.image.read_bytes())
        print(observation)
        if a.out:
            a.out.write_text(json.dumps(observation,indent=2,sort_keys=True)+"\n")
