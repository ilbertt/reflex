"""Real, blocked workers receive jobs selected by a fresh native lifecycle program or packet replay."""
import argparse
from pathlib import Path
from .benchmark import raw_save, read, save
from .trials import run, summarize

def verdict(raw):
    install=[t for t in raw["trace"] if t["action"]=="install"]
    changed=install[1]
    result=summarize(raw)
    return dict(method=raw["method"], source="fresh model" if raw["inference"] else "replayed stream",
                initial_valid=install[0]["ok"],revision_valid=changed["ok"], unchanged_work=changed["before"]==changed["after"],
                pending_at_revision=sum(x[1]=="queued" for x in changed["before"]),
                done_at_revision=sum(x[1]=="done" for x in changed["before"]),
                running_at_revision=sum(x[1]=="running" for x in changed["before"]),
                asleep_worker_ps_states=raw["idle"]["ps_states"],output_count=result["correct_outputs"],jobs=result["jobs"],
                decisions_correct=result["full_decisions_correct"],decisions=result["full_decisions"],
                elapsed_timer_events=sum(t["action"]=="expiry" for t in raw["trace"]),
                generation=raw["inference"],routine_event_count=result["routine_events"],routine_inference_count=0)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--policies",type=Path,required=True)
    p.add_argument("--adapter",type=Path)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    generate=None
    if args.adapter:
        from ..learning.model import Emitter
        generate=Emitter(args.adapter)
    raw=run(read(args.policies),"generated",11,demo=True,generate=generate)
    raw_save(args.output/"demo.json.gz",raw)
    result=verdict(raw)
    save(args.output/"demo-summary.json",result)
    print(result)

if __name__=="__main__":
    main()
