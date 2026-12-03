"""Deterministic aggregate measurements. This module imports no neural runtime."""
from .event_abi import A
from .model_codec import EDGE, SLOT


def operands(packets):
    slots=[];edges=[];structure=[]
    for p in packets:
        if len(p)<2 or p[0]!=A.ADD:continue
        op=p[1];structure.append(op)
        pos=SLOT.get(op)
        if pos is not None and len(p)>2+pos:slots.append([op,p[2+pos]])
        for i in EDGE.get(op,()):
            if len(p)>2+i:edges.append([op,i,p[2+i]])
    return slots,edges,structure


def metrics(trials):
    keys=("success","installed","events","offered","correct_events","data_preserved","pending_trajectory_exact",
          "resource_limits","jobs_completed","jobs_expected","deadlines_met","deadlines","file_bindings_correct","file_bindings_total")
    out={k:sum(r["execution"][k] for r in trials) for k in keys}
    out.update(n=len(trials),forward_passes=sum(r["generation"]["forward_passes"] for r in trials),
               construction_seconds=sum(r["generation"]["seconds"] for r in trials),complete=sum(r["generation"]["stopped"] for r in trials),
               slot_exact=sum(r["slot_exact"] for r in trials if r["slot_applicable"]),
               slot_applicable=sum(r["slot_applicable"] for r in trials),
               edge_exact=sum(r["edge_exact"] for r in trials),structure_exact=sum(r["structure_exact"] for r in trials))
    return out


