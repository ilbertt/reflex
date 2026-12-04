"""Generate both ends of each of the 24 linked-object cases and exercise their protected code."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from pathlib import Path
import random

from experiments.native_modality_v10.machine.transport import Terminal
from .oracle import value

LOW, HIGH = -(1 << 31), (1 << 31) - 1


def observed(lines, kind):
    return [list(map(int, line.split()[1:])) for line in lines if line.startswith(kind + " ")]


def checked(n):
    return n if LOW <= n <= HIGH else None


def requested(row, xs, last, fold):
    acc=0
    for x in xs:
        gated=x if (x < row["threshold"] if row["below"] else x > row["threshold"]) else 0
        part=checked(gated*gated if row["group"]=="linked-square" else 3*gated if row["group"]=="linked-scale" else gated)
        if part is None:return None
        acc=checked((last if row["group"]=="linked-last" else acc)+part)
        if acc is None:return None
    return acc


def check_group(image, rows, group):
    limit=(3,5,-2)[group]
    word="less" if group==2 else "greater"
    prompt=f"Sum only items {word} than {limit}."
    rng=random.Random(9203+group)
    audits=[]
    with Terminal(image) as device:
        start=device.request("/inspect")
        assert all(r[1:4]==[0,0,0] for r in observed(start,"STATE"))
        device.request("/use 0")
        device.request("/mode 1")
        initial=device.request(prompt)
        callee=observed(initial,"ROW")
        rc,slot,version=observed(initial,"INSTALL")[-1]
        assert rc==0 and slot==0 and version==1,initial
        probes=[]
        for x in [limit-1,limit,limit+1,-9,17]+[rng.randint(-30,30) for _ in range(6)]:
            reply=device.request(f"/run {x} 3")
            result=observed(reply,"RESULT")[0]
            target=x if (x<limit if group==2 else x>limit) else 0
            probes.append(dict(x=x,wanted=target,observed=result[3],lines=reply))
            assert result[0]==0 and result[3]==value(callee,x,3,0,0),reply
        base_good=all(p["wanted"]==p["observed"] for p in probes)
        # All three frozen emitted callees use no LAST/CALL, so their outputs are independent
        # of previous probes. A different shape is recorded and fails the mechanical gate.
        assert not any(node[0] in (4,12) for node in callee)
        device.request("/use 1")
        device.request("/mode 7")
        last=0;rev=0;installed=[]
        for row in rows:
            before=(rev,last)
            lines=device.request(row["prompt"])
            proposal=observed(lines,"ROW")
            status,slot,new_revision=observed(lines,"INSTALL")[-1]
            state=observed(lines,"STATE")[-1]
            assert slot==1 and new_revision==rev+int(status==0) and state[2]==last
            if status==0:
                installed=proposal;rev=new_revision
            sets=[("scalar",[x],rng.randint(-8,8)) for x in (limit-1,limit,limit+1,-4,0,9,50000)]
            sets.extend(("scalar",[rng.randint(-20,25)],rng.randint(-20,20)) for _ in range(4))
            sets.extend(("fold",data,0) for data in ([limit-1,limit,limit+1],[4,-9,7],[-3,0,2,8],[50000,50001]))
            sets.extend(("fold",[rng.randint(-14,21) for _ in range(rng.randint(2,7))],0) for _ in range(6))
            checks=[]
            for kind,xs,y in sets:
                old=last
                expected=requested(row,xs,old,kind=="fold")
                if installed:
                    acc=0
                    for x in xs:
                        acc=value(installed,x,y,acc,old,callee)
                        if acc is None:break
                else:acc=None
                cmd=("/fold "+" ".join(map(str,xs))) if kind=="fold" else f"/run {xs[0]} {y}"
                reply=device.request(cmd)
                result=observed(reply,"RESULT")[0]
                observed_state=observed(reply,"STATE")[0]
                execution_rc,_,actual_rev,answer=result[:4]
                assert actual_rev==rev
                assert (execution_rc==0)==(acc is not None),(row["id"],cmd,acc,reply)
                if execution_rc==0:
                    assert answer==acc,(row["id"],cmd,acc,reply)
                    last=answer
                assert observed_state[2]==last
                correct=(acc is not None and acc==expected) or (acc is None and expected is None and bool(installed))
                checks.append(dict(command=cmd,before_last=old,requested=expected,compiled_oracle=acc,
                                   correct=correct,reply=reply))
            passed=bool(base_good and status==0 and all(p["correct"] for p in checks))
            audits.append(dict(id=row["id"],kind=row["kind"],group=row["group"],prompt=row["prompt"],before=before,
                               emitted=proposal,install_status=status,revision=rev,emitted_call=any(v[0]==12 for v in proposal),
                               lines=lines,checks=checks,exact=passed))
            print(row["id"],status,passed,flush=True)
        return dict(group=group,threshold=limit,below=group==2,boot_ns=device.boot_ns,clock=device.cycles_per_ms,
                    callee_prompt=prompt,callee_rows=callee,callee_lines=initial,callee_exact=base_good,callee_probes=probes,
                    cases=audits)


def run(image,data,out,jobs):
    source=json.loads(gzip.decompress((data/"corpus.json.gz").read_bytes()))["held"]
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        groups=list(pool.map(lambda i:check_group(image,[r for r in source if int(r["id"].split(".")[1])==i],i),range(3)))
    out.mkdir(parents=True,exist_ok=True)
    (out/"guest.json.gz").write_bytes(gzip.compress(json.dumps(groups,sort_keys=True,separators=(",",":")).encode(),mtime=0))
    audit(groups,data,out)


def audit(groups,data,out):
    cases=[r for g in groups for r in g["cases"]]
    selected=json.loads((data/"summary.json").read_bytes())["selected"]
    predicted=json.loads(gzip.decompress((data/f"{selected}.json.gz").read_bytes()))["held"]
    reference={r["id"]:r for r in predicted}
    overflow=0;no_forward=0;no_revision=0;matches=0
    for group in groups:
        for record in group["cases"]:
            truth=reference[record["id"]]
            expected=truth["rows"] or []
            assert record["emitted"]==expected and record["exact"]==truth["exact"],record["id"]
            matches+=1
            prev_revision,prev_last=record["before"]
            installed=observed(record["lines"],"STATE")[-1]
            assert installed[2]==prev_last
            assert installed[1]==prev_revision+int(record["install_status"]==0)
            no_revision+=int(record["install_status"]!=0)
            calls=observed(record["lines"],"DONE")[-1][4]
            for item in record["checks"]:
                rc,slot,version,answer,count,fold,forwards=observed(item["reply"],"RESULT")[0]
                assert forwards==calls and slot==1 and version==installed[1]
                no_forward+=1
                if item["compiled_oracle"] is None:
                    # In this panel the first caller under each gate succeeds before the
                    # first refusal; all later invocations have an installed object.
                    assert rc==6 and observed(item["reply"],"STATE")[-1][2]==item["before_last"]
                    overflow+=1
    report=dict(callees=len(groups),callees_exact=sum(g["callee_exact"] for g in groups),cases=len(cases),boots=len(groups),
                correct=sum(r["exact"] for r in cases),calls_installed=sum(r["install_status"]==0 and r["emitted_call"] for r in cases),
                total_callee_probes=sum(len(g["callee_probes"]) for g in groups),
                total_caller_probes=sum(len(r["checks"]) for r in cases),accepted=sum(r["install_status"]==0 for r in cases),
                exact_cpu_streams_and_verdicts=matches,verified_unchanged_forward_count=no_forward,
                checked_overflow_rollbacks=overflow,rejected_install_rollbacks=no_revision,
                cases_by_wording={k:dict(exact=sum(r["exact"] for r in cases if r["kind"]==k),
                                         n=sum(r["kind"]==k for r in cases)) for k in ("supported","independent")})
    assert report["cases"]==24
    (out/"guest-summary.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    print(report,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("data","out"):p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--image",type=Path);p.add_argument("--audit-only",action="store_true")
    p.add_argument("--jobs",type=int,choices=(1,2,3),default=3)
    a=p.parse_args()
    if a.audit_only:audit(json.loads(gzip.decompress((a.out/"guest.json.gz").read_bytes())),a.data,a.out)
    elif a.image:run(a.image,a.data,a.out,a.jobs)
    else:p.error("provide --image or --audit-only")
