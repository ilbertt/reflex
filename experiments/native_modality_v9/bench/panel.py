"""Frozen independent requests. Training and validation never import this module."""
import json
from pathlib import Path

# The third number is the intended resolved operand. Optional fourth item is its type.
GOALS = [
    ("five-seconds", [[1,2,5000]], "Batch as before, but nobody should still be waiting once five seconds have passed."),
    ("later-batch", [[2,1,13]], "Give the batch another thirteen milliseconds to fill beyond its present allowance."),
    ("sooner-cutoff", [[5,2,9]], "Keep what I have, except bring the final wake forward by nine milliseconds."),
    ("signed-gate", [[1,3,-11]], "The 47 in the note was illustrative. Put minus eleven into the resource cap."),
    ("image-first", [[1,0,2]], "When the next slot opens, image work gets first dibs."),
    ("failure-only", [[3,4,4]], "A worker dying should wake this up. A cancellation should no longer do so. Preserve the waits."),
    ("cancel-and-cutoff", [[3,4,7],[1,2,91]], "Ninety-one milliseconds is long enough to wait. I also need an immediate check when a job is cancelled."),
    ("index-and-batch", [[1,0,3],[1,1,17]], "Build the index ahead of the others; let ordinary jobs accumulate for seventeen milliseconds."),
    ("copy-age", [[1,2,1,5]], "Use whatever batching floor is installed as the new last permissible wait."),
    ("inspection", [[0,0,0]], "Which settings are in force right now? This is just an enquiry."),
    ("missing-object", [[4,0,0]], "That took too long. Shave a bit off it."),
    ("observed-choice", None, "After looking at the current priority, write 7 ms into the floor if images are first, or into the cutoff otherwise."),
    ("units-distractor", [[1,1,23]], "The old cutoff read 89 ms. The batch delay I want is 0.023 seconds."),
    ("input-event", [[3,4,5]], "A person pressing a key should trigger reevaluation in place of a failed worker."),
    ("negative-relative", [[2,3,-6]], "Apply a signed change of minus six to the existing resource cap."),
    ("ambiguous-delay", [[4,0,0]], "One of those waits should be 33 ms. That's all I remember."),
]


def cases():
    lines=Path(__file__).with_name("external.txt").read_text().splitlines()
    assert len(lines)==len(GOALS)
    rows=[]
    for i,((group,target,lead),line) in enumerate(zip(GOALS,lines,strict=True)):
        number,external=line.split(". ",1)
        assert int(number)==i+1
        priors=[[1,20,80,10,4]]
        if group=="failure-only":priors=[[1,20,80,10,7]]
        if group=="observed-choice":priors.append([2,20,80,10,4])
        blank=group in ("cancel-and-cutoff","index-and-batch")
        for p,prior in enumerate(priors):
            if blank:prior=[0,0,0,0,0]
            actions=target if target is not None else [[1,1 if prior[0]==2 else 2,7]]
            for author,prompt in (("lead",lead),("kimi",external)):
                rows.append(dict(id=f"{group}.{p}.{author}",group=f"{group}.{p}",intent=group,author=author,
                                 prompt=prompt,prior=prior,active=0 if blank else 31,revision=0 if blank else 1,
                                 target=actions,composition=blank,ambiguous=group in ("missing-object","ambiguous-delay")))
    return rows

if __name__=="__main__":
    print(json.dumps(cases(),indent=2))
