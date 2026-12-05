"""Write the compact findings table from complete, independently replayable transaction summaries."""
import argparse
from pathlib import Path
from experiments.native_modality_v11.study.experiment import read
from .guest import BUDGETS
def build(out):
    s=read(out/"summary.json"); arms=s["arms"]
    lines=["# Discovery results", "", "Every entry in the main table covers the same 24 primary requests across 12 goals. Correct installations pass the frozen finite verifier. The experiment report gives the separate scalar adjudication.", "",
        "| Budget | Method | Correct | Wrong | Abstained | Eventual correct candidate | Primitive executions | Questions | Median active seconds |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for budget in BUDGETS:
        for name in ("A","B","C","D","multistart","D-grammar"):
            r=arms[budget+"-"+name]["primary"]
            lines.append(f"| {budget} | {name} | {r['correct']} | {r['wrong']} | {r['abstained']} | {r['eventual_coverage']} | {r['costs']['primitive_executions']:,} | {r['questions']} | {r['times']['active_ms']['median']/1000:.3f} |")
    lines+=["","A uses model-free search. B uses neural roots with fixed search. C learns which graph edits to evaluate. D adapts its choice of learned or ordered edits. Multistart gives A additional deterministic starting points. D-grammar adds model-free grammar draws to the mixture.", "",
        "## Paired primary comparisons",""]
    for b in BUDGETS:
        p=s["paired_against_A"][b+"-C"]["correct"];a=arms[b+"-A"]["primary"];c=arms[b+"-C"]["primary"]
        lines.append(f"Under the {b} condition, A alone solved {p['a_only']} requests, C alone solved {p['b_only']}, and both solved {p['both']}. The exact two-sided goal-cluster randomization p-value was {p['paired_group_randomization_p']:.4f}, or {s['primary_holm_p'][b]:.4f} after Holm correction. A recovered {a['recovered_after_initial_miss']} requests after every initial candidate failed. C recovered {c['recovered_after_initial_miss']}.")
        lines.append("")
    lines+=["## Clarification and guidance ablations","","All review and policy ablations use C and the 4,096-execution cap, with up to three replies.", "",
         "| Method | Correct | Wrong | Abstained | Questions | Contradicted an all-wrong unanimous pool |","|---|---:|---:|---:|---:|---:|"]
    for name in ("no-review","v11-review","v12-review","C","adaptive-review","fixed-actions","permuted-prompt","permuted-feedback"):
        r=arms["exec-"+name]["primary"]
        lines.append(f"| {name} | {r['correct']} | {r['wrong']} | {r['abstained']} | {r['questions']} | {r['contradicted_unanimous_wrong']} |")
    lines+=["","## Transfer and textual controls","","Four additional externally authored requests were run separately.", "",
         "| Budget | Method | Correct | Wrong | Abstained | Eventual correct candidate |","|---|---|---:|---:|---:|---:|"]
    for b in BUDGETS:
        for n in ("A","B","C","D","multistart","D-grammar"):
            r=arms[b+"-"+n]["transfer"]
            lines.append(f"| {b} | {n} | {r['correct']} | {r['wrong']} | {r['abstained']} | {r['eventual_coverage']} |")
    lines+=["","The four-proposal comparison uses the same numerical clarification and selection procedure for both systems.", "",
           "| Cohort and proposal source | Correct selections | Wrong selections | Abstained | Correct candidate present | Questions |",
           "|---|---:|---:|---:|---:|---:|"]
    for n,r in s["textual"].items():
        lines.append(f"| {n.replace('_',' ')} | {r['correct']} | {r['wrong']} | {r['abstained']} | {r['coverage']} | {r['questions']} |")
    lines+=["", "The complete machine-readable results include per-category outcomes, conditional precision and its Wilson interval, clock and verification costs, unused execution capacity, wall overruns, first-correct admission, retrieval and independent CPU checks for each treatment. Per-request records retain every candidate, question, answer and final disposition. [Methods](METHODS.md) · [Preregistration](PROTOCOL.md)",""]
    return "\n".join(lines)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--dest",type=Path,required=True);a=p.parse_args();a.dest.write_text(build(a.out))
