"""Fresh, serial-only workspace session with the host model and network disabled."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from .machine.transport import Terminal,command


def rows(lines,kind):
    return [[int(n) for n in line.split()[1:]] for line in lines if line.startswith(kind+" ")]


def guard(image):
    permitted=command(image);launched=[]
    assert not {"torch","numpy","transformers","safetensors"}.intersection(sys.modules)
    def audit(event,args):
        if event=="subprocess.Popen":
            if launched or list(args[1])!=permitted:raise RuntimeError("unexpected child process")
            launched.append(Path(args[0]).name)
        if event.startswith("socket.") or event in ("os.exec","os.posix_spawn","os.system"):raise RuntimeError("external transport disabled")
        if event=="import" and str(args[0]).split(".")[0] in ("torch","numpy","transformers","safetensors"):
            raise RuntimeError("host model library disabled")
    sys.addaudithook(audit)
    return launched


def cast(path,transcript):
    with path.open("w") as f:
        f.write(json.dumps(dict(version=2,width=132,height=40,title="Reflex v10 standalone numerical workspace"))+"\n")
        for r in transcript:
            text=("> " if r["direction"]=="human" else "")+r["line"]
            f.write(json.dumps([round(r["ns"]/1e9,6),"o",text+"\r\n"])+"\n")


def run(image,out):
    out.mkdir(parents=True,exist_ok=True)
    launched=guard(image)
    steps=[]
    with Terminal(image) as device:
        def issue(text):
            start=time.monotonic_ns();lines=device.request(text)
            steps.append(dict(input=text,lines=lines,wall_ms=(time.monotonic_ns()-start)/1e6))
            return lines
        def exact(text,expected):
            result=rows(issue(text),"RESULT")[0]
            assert result[0]==0 and result[3]==expected,(text,expected,result)
            return result
        blank=issue("/inspect")
        assert all(r[1:4]==[0,0,0] for r in rows(blank,"STATE"))
        issue("/mode 1")
        create=issue("Add x and y.")
        assert rows(create,"ROUTE")==[[2]] and rows(create,"INSTALL")[-1][0]==0
        exact("/run 6 9",15)
        issue("/mode 3")
        change=issue("Add x to the previous result.")
        assert rows(change,"STATE")[-1][2]==15
        first=exact("/run 4 0",19)
        cached=issue("Add x to the previous result.")
        assert rows(cached,"ROUTE")==[[0]]
        second=exact("/run -3 0",16)
        assert first[-1]==second[-1]
        issue("/after 20 5 0")
        ev=device.wait_event()
        timer=rows([ev],"EVENT")[0]
        assert timer[0]==0 and timer[3]==21 and timer[-1]==second[-1]
        # Fresh foundations create and then semantically reuse the one existing object.
        issue("/reset");issue("/mode 1")
        issue("Multiply x by y.");exact("/run 6 9",54)
        issue("/mode 5")
        recalled=issue("For each pair I enter, give me their product.")
        assert rows(recalled,"ROUTE")==[[0]]
        exact("/run -3 8",-24)
        # Build a filter with Qwen. Calling it with ACC=0 yields x above 3, otherwise 0.
        issue("/reset");issue("/mode 1");source=issue("Sum only items greater than 3.")
        assert rows(source,"INSTALL")[-1][0]==0
        exact("/fold -3 2 3 4 7",11)
        issue("/use 1");issue("/mode 7")
        linked=issue("For each item, square the output of object zero and add it to the accumulator.")
        assert rows(linked,"INSTALL")[-1][0]==0 and any(r[0]==12 for r in rows(linked,"ROW"))
        squared=exact("/fold -3 2 3 4 7",65)
        revised=issue("For each item, multiply the output of object zero by 3 and add it to the accumulator.")
        assert rows(revised,"STATE")[-1][2]==squared[3]
        scaled=exact("/fold -3 2 3 4 7",33)
        independent=issue("Pass the measurements through slot zero and tally the amount it gives back for each one.")
        summed=exact("/fold -3 2 3 4 7",11)
        bad_phrase=issue("Whenever the first tool returns a value, let three times that value contribute to my batch total.")
        bad_result=issue("/fold -3 2 3 4 7")
        # A wrong but valid graph may execute. Keep both receipts to expose it.
        final=issue("/inspect")
        result=dict(image_sha256=hashlib.sha256(image.read_bytes()).hexdigest(),boot_ms=device.boot_ns/1e6,tsc_per_ms=device.cycles_per_ms,
                    child_launches=launched,qemu_argv=[Path(x).name if i==0 or x==str(image.resolve()) else x for i,x in enumerate(device.command)],
                    blank_state=rows(blank,"STATE"),final_state=rows(final,"STATE"),initial_forward=rows(create,"PROFILE")[0][7],
                    cache_route=rows(cached,"ROUTE")[0][0],semantic_reuse=rows(recalled,"ROUTE")[0][0]==0,
                    retained_arithmetic=[15,19,16,21],timer=timer,filter_result=11,squared=squared[3],scaled=scaled[3],summed=summed[3],
                    independent_caller=rows(independent,"ROW"),failed_composition_status=rows(bad_phrase,"DONE")[0][0],
                    failed_composition_outcome=rows(bad_result,"RESULT")[0],expected_scaled=33,
                    memory=rows(final,"MEMORY")[0],storage=rows(final,"STORAGE")[0],steps=steps,transcript=device.transcript)
    cast(out/"standalone.cast",result["transcript"])
    (out/"standalone.json").write_text(json.dumps(result,sort_keys=True,indent=2)+"\n")
    print("Disconnected calculator; running results",result["retained_arithmetic"],"linked fold results",result["squared"],result["scaled"],result["summed"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--image",required=True,type=Path);p.add_argument("--out",required=True,type=Path)
    a=p.parse_args();run(a.image,a.out)
