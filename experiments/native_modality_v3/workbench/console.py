"""Interactive numerical workbench. A new directory starts with zero applications."""
import argparse
import gc
import json
import sys
from pathlib import Path
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from workbench import paths
from workbench.runtime import Workbench,load_engine


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--backbone")
    p.add_argument("--adapter")
    p.add_argument("--patch-adapter",help="observed-block editor; defaults to the constructor")
    p.add_argument("--binder")
    p.add_argument("--capacity",type=int,default=65536)
    p.add_argument("--a",type=int,default=1)
    p.add_argument("--b",type=int,default=3)
    p.add_argument("--resume",type=int)
    p.add_argument("--event",nargs=4,type=int,metavar=("KEYS","X","Y","ASCII"))
    a=p.parse_args()
    desk=Workbench(a.root)
    if a.resume:desk.open(a.resume)
    if a.event is not None:
        event=desk.event(*a.event)
        neural_modules=[m for m in ("torch","modeling","transformers","binding.selector") if m in sys.modules]
        print(json.dumps(dict(model_loaded=bool(neural_modules),neural_modules=neural_modules,event=event)))
        return
    model=binder=observation=None
    loaded=None
    def engine_for(adapter):
        nonlocal model,loaded
        if model is None or loaded!=adapter:
            model=None
            gc.collect()
            model=load_engine(a.backbone,adapter)
            loaded=adapter
        return model
    print("new REQUEST | apps | open ID | input A B | event KEYS X Y [ASCII] | inspect | "
          "volume-create BYTES | mount VOLUME OFFSET | volume-read VOLUME START COUNT | read OFFSET BYTES | text OFFSET BYTES | png PATH | inspect-model REQUEST | modify REQUEST | patch HANDLE REQUEST | rollback | quit")
    while True:
        try:
            cmd,_,rest=input("workbench> ").strip().partition(" ")
            if not cmd:continue
            if cmd in ("quit","exit"):break
            if cmd=="apps":print(desk.tickets());continue
            if cmd=="open":print(desk.open(int(rest)).version);continue
            if cmd=="volume-create":print(desk.allocate_volume(int(rest,0)));continue
            if cmd=="mount":print(json.dumps(desk.mount_volume(*(int(x,0) for x in rest.split()))));continue
            if cmd=="volume-read":
                vid,start,size=(int(x,0) for x in rest.split())
                ver,data=desk.volume_snapshot(vid)
                if start<0 or size<0 or start+size>len(data):raise ValueError("read outside volume")
                print(json.dumps(dict(version=ver,hex=data[start:start+size].hex())))
                continue
            if cmd=="new" or desk.ticket is None and cmd not in {"inspect","input","event","read","text","png","modify","inspect-model","patch","rollback"}:
                attempts=a.root/"attempts"
                attempts.mkdir(exist_ok=True)
                dest=Path(tempfile.mkdtemp(dir=attempts,prefix="create-"))
                print(desk.create(engine_for(a.adapter),rest if cmd=="new" else cmd+" "+rest,dest,a=a.a,b=a.b,capacity=a.capacity))
                continue
            if cmd=="inspect":print(json.dumps(desk.inspect()))
            elif cmd=="input":print(desk.inputs(*(int(x,0) for x in rest.split())).version)
            elif cmd=="event":print(json.dumps(desk.event(*(int(x,0) for x in rest.split()))))
            elif cmd in ("read","text"):
                offset,length=(int(x,0) for x in rest.split())
                data=desk.read(1,offset,length)
                print(data.hex(" ") if cmd=="read" else "".join(chr(c) if 32<=c<127 else "." for c in data))
            elif cmd=="png":print(desk.picture(Path(rest)))
            elif cmd=="inspect-model":
                observation=desk.model_read(engine_for(paths.V1/"adapters/edit.safetensors"),rest)
                with (a.root/"controls.jsonl").open("a") as out:out.write(json.dumps(observation)+"\n")
                print(json.dumps(observation))
            elif cmd=="modify":
                if binder is None:
                    if not a.binder:raise ValueError("modification requires --binder")
                    from binding.selector import load
                    binder=load(a.binder)
                _,_,receipt=desk.personalize(binder,rest,observation)
                observation=None
                with (a.root/"controls.jsonl").open("a") as out:out.write(json.dumps(receipt)+"\n")
                print(json.dumps(receipt))
            elif cmd=="patch":
                h,_,prompt=rest.partition(" ")
                if not prompt.strip():raise ValueError("supply a block handle and a request")
                receipt=desk.patch_program(engine_for(a.patch_adapter or a.adapter),int(h,0),prompt)
                with (a.root/"patches.jsonl").open("a") as out:out.write(json.dumps(receipt)+"\n")
                print(json.dumps(receipt))
            elif cmd=="rollback":
                from kernel import Op
                print(desk.request(Op.ROLLBACK,version=desk.request(Op.OBSERVE).version).version)
            else:raise ValueError("unknown workbench command")
        except (ValueError,OSError,RuntimeError,TypeError) as e:
            print(e)
        except (EOFError,KeyboardInterrupt):break


if __name__=="__main__":main()
