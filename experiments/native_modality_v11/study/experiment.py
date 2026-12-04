"""Compare verified native construction and answer-only interactions on the frozen independent panel."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import tempfile
import random
from .oracle import Judge,target_answer,candidate_answer
from .interaction import simulate,unique,compact_trace


def read(path):
    raw=Path(path).read_bytes()
    return json.loads(gzip.decompress(raw) if Path(path).suffix==".gz" else raw)


def write(path,data):
    encoded=json.dumps(data,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    if path.suffix==".gz":path.write_bytes(gzip.compress(encoded,mtime=0))
    else:path.write_text(json.dumps(data,sort_keys=True,indent=2,allow_nan=False)+"\n")


def disposition(case,judge,program,questions=(),reason=""):
    committed=bool(program)
    full=judge.assess(program)
    # A numerical abstention (including an inability to implement an ambiguous request)
    # preserves state. Report ambiguous and determinate cases separately.
    return dict(exact=full["exact"] if committed else bool(case["ambiguous"]),
                correct_commit=bool(committed and full["exact"]),committed=committed,
                incorrect_commit=committed and not full["exact"],abstained=not committed,
                checks=full["probes"],first_error=full["first_error"],questions=len(questions),
                reason=reason,rows=program)


def summarize(rows,arm):
    records=[r["arms"][arm] for r in rows]
    committed=sum(r["committed"] for r in records)
    correct=sum(r["correct_commit"] for r in records)
    groups=defaultdict(list)
    for row,r in zip(rows,records,strict=True):groups[row["group"]].append(r["exact"])
    q=sum(r["questions"] for r in records)
    return dict(n=len(records),complete=sum(r["exact"] for r in records),correct_commits=correct,
                commits=committed,incorrect_commits=committed-correct,abstained=len(records)-committed,
                commit_precision=correct/committed if committed else None,
                groups=len(groups),both_wordings=sum(all(v) for v in groups.values()),questions=q,
                questions_per_correct_commit=q/correct if correct else None,
                questions_on_correct_commits=sum(r["questions"] for r in records if r["correct_commit"]),
                novel_exact=sum(row["held_composition"] and r["exact"] for row,r in zip(rows,records)),
                novel_n=sum(bool(row["held_composition"]) for row in rows),
                ambiguous_abstain=sum(row["ambiguous"] and r["abstained"] for row,r in zip(rows,records)),
                ambiguous_n=sum(bool(row["ambiguous"]) for row in rows))


def make_ask():
    from ..search.native import choose
    def ask(pool,alive,method,budget,asked,callee):
        if method==3 and len(asked)<3:
            rng=random.Random(920031+len(asked))
            x,y,a,last,nxt=(rng.randint(-16,16) for _ in range(5))
            kind=rng.randrange(3)
            return (x,y,a,last,kind,nxt if kind else 0),dict(probes=1,executions=0,separated_pairs=0,live_pairs=len(alive)*(len(alive)-1)//2,distinct=0)
        return choose([c["rows"] for c in pool],alive,2 if method==3 else method,budget,asked,callee=callee)
    return ask


def main_study(ev10,features,out,replay=False,text_path=None):
    from ..gen.host import Generator,read_features
    from ..bench.panel import cases
    from experiments.native_modality_v10.learn.oracle import typed
    out.mkdir(parents=True,exist_ok=True)
    data=read_features(features)
    calibration=read(ev10/"router/calibration.json")["policy"]
    ask=make_ask()
    textual={r["id"]:r["candidates"] for r in read(text_path)} if text_path else {}
    records=[]
    with tempfile.TemporaryDirectory() as tmp:
        generator=Generator(ev10,data,Path(tmp))
        for case in cases():
            text=case["prompt"];callee=case.get("prior_slot0")
            judge=Judge(case);arms={};traces={}
            g_args=dict(text=text,caller=bool(callee),callee=callee)
            stock={a:generator.greedy(text,a) for a in ("foundation","compact","distilled")}
            for arm,obj in stock.items():
                p=obj["rows"]
                valid=typed(p,callee)
                arms["greedy_"+arm]=disposition(case,judge,p if p and valid else None,reason="valid program" if p and valid else "explicit decline" if p==[] else "invalid prediction")
                if not valid:arms["greedy_"+arm]["exact"]=False
            f=stock[calibration["compact_arm"]];fast=f["valid"] and f["confidence"]>=calibration["cutoff"]
            arms["hierarchy"]=dict(arms["greedy_"+calibration["compact_arm"] if fast else "greedy_foundation"],fast=fast)
            provenance=[]
            def generate(wave,cap,answers=()):
                offered=generator.generate(**g_args,wave=wave,cap=cap,answers=answers)
                origin={str(c["rank"]):generator.edit_origin(c["rank"]) for c in offered if c["source"]>=4}
                parents={str(k):v for k,v in generator.parents().items()}
                provenance.append(dict(wave=wave,answers=answers,counts=dict(generator.last_stats),parents=parents,edits=origin))
                return offered
            initial=unique(generate(wave=0,cap=16),callee)
            reserve=unique(generate(wave=1,cap=32),callee)
            seen_unlabelled=unique(initial+reserve,callee)
            def expansion(history):
                hints=[[*q[:4],*ans] for q,ans in history if q[4]==0]
                return generate(wave=1,cap=32,answers=hints)
            coverage={}
            for name,pool in [(f"compact{k}",initial[:k]) for k in (1,5,16)]+[(f"union{k}",seen_unlabelled[:k]) for k in (16,32,48)]:
                winners=[i+1 for i,c in enumerate(pool) if judge.assess(c["rows"])["exact"]]
                coverage[name]=dict(offered=len(pool),present=bool(winners),first=winners[0] if winners else None)
            arms["beam_first"]=disposition(case,judge,initial[0]["rows"] if initial else None)
            strategies=[
                ("four_one_shot",initial[:4],False,2,True,0),("four_clarified",initial[:4],False,2,True,3),
                ("fixed_random",initial,False,3,True,3),("random_no_expansion",initial,False,0,True,3),("first_separation",initial,False,1,True,3),
                ("information_no_expansion",initial,False,2,True,3),("disagreement_only",initial,False,2,True,3),("information_with_revision",initial,True,2,True,3),
                ("permissive_with_revision",initial,True,2,False,3)]
            if textual:
                txt=unique(textual[case["id"]],callee)
                strategies.extend([("text_four_one_shot",txt,False,2,True,0),("text_four_clarified",txt,False,2,True,3)])
            for name,pool,rev,method,strict,budget in strategies:
                if budget==0:
                    arms[name]=disposition(case,judge,pool[0]["rows"] if pool else None);continue
                result=simulate(pool,callee,lambda q:target_answer(case,q),ask,expansion if rev else None,budget,method,strict,require_example=name!="disagreement_only")
                i=result["selected"]
                p=result["pool"][i]["rows"] if i is not None else None
                arms[name]=disposition(case,judge,p,result["questions"],result["reason"])
                arms[name]["source"]=result["pool"][i]["source"] if i is not None else None
                arms[name]["any_correct_after_generation"]=any(judge.assess(c["rows"])["exact"] for c in result["pool"])
                arms[name]["waves"]=result["waves"]
                traces[name]=dict(**compact_trace(result),pool=result["pool"])
            # Learned validation margin authorizes a direct decision only in this diagnostic arm.
            arms["confidence_or_interact"]=dict(arms["hierarchy"] if fast else arms["information_with_revision"],fast=fast)
            records.append(dict(provenance=provenance,id=case["id"],group=case["group"],author=case["author"],
                                ambiguous=case["ambiguous"],held_composition=case["held_composition"],prompt=text,
                                coverage=coverage,initial=initial,reserve=reserve,arms=arms,traces=traces))
            print(case["id"],len(initial),coverage["compact16"]["present"],arms["information_with_revision"]["reason"],flush=True)
    metrics={name:summarize(records,name) for name in records[0]["arms"]}
    coverage={key:sum(r["coverage"][key]["present"] for r in records) for key in records[0]["coverage"]}
    rev=[r for r in records if not r["ambiguous"] and not r["coverage"]["compact16"]["present"]]
    result=dict(methods=metrics,coverage=coverage,determinate=sum(not r["ambiguous"] for r in records),
                among_initially_uncovered=dict(n=len(rev),expanded=sum(r["arms"]["information_with_revision"]["waves"]==2 for r in rev),
                    any_correct_after=sum(r["arms"]["information_with_revision"]["any_correct_after_generation"] for r in rev),
                    recovered=sum(r["arms"]["information_with_revision"]["correct_commit"] for r in rev)))
    for name,val in (("comparisons.json.gz",records),("summary.json",result)):
        if replay:
            assert json.loads(json.dumps(val))==read(out/name),name
        else:write(out/name,val)
    print(json.dumps(result,sort_keys=True))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("v10","features","out"):p.add_argument("--"+k,required=True,type=Path)
    p.add_argument("--text",type=Path);p.add_argument("--replay",action="store_true")
    a=p.parse_args();main_study(a.v10,a.features,a.out,a.replay,a.text)
