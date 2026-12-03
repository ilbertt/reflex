"""Independent CPU reconstruction of exported effect controllers and deployment decisions."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from safetensors.torch import load_file
import torch

from .. import storage as vm
from ..controller_codec import numeric_features, request_features
from . import fixtures as fx
from .controls import installed_calls
from .study import Decoder


def read_catalog(reply):
    out = torch.zeros(1,5,48)
    pos = 2
    for _ in range(reply[1]):
        slot, revision, inbox, result, count, n = reply[pos:pos+6]
        pos += 6
        if slot <= 5:
            digits = (revision,inbox,result,count,*reply[pos:pos+n])
            out[0,slot-1] = torch.from_numpy(numeric_features(digits,48))
        pos += n
    assert pos==len(reply)
    return out


@torch.inference_mode()
def generate(weights,prompt,session,memory,oracle_slots=()):
    """No case object, target effect, layout seed, or teacher is available here."""
    table = torch.zeros(1,5,48)
    packets,replies,calls,interventions = [],[],[],[]
    passes = stops = 0
    parts = prompt.split("; then ")
    for i,clause in enumerate(parts):
        context = torch.from_numpy(request_features(clause)).unsqueeze(0)
        position = torch.tensor([[int(i==0),int(i+1==len(parts))]],dtype=torch.float32)
        preds,pointers = weights(context,position,table)
        passes += 1
        for line in range(preds.shape[1]):
            fields = preds[0,line].argmax(dim=-1).tolist()
            if fields[0]==1:
                stops += 1
                break
            packet = []
            for field in fields:
                if field==2:
                    break
                if field<3:
                    packet = []
                    break
                packet.append(field-3)
            if memory and packet[:2]==[vm.APPEND,vm.CALL]:
                learned = int(pointers[0,line].argmax())+1
                calls.append([i,learned])
                slot = learned
                if i < len(oracle_slots):
                    slot = oracle_slots[i]
                    interventions.append([i,learned,slot])
                packet = [vm.APPEND,vm.CALL,slot]
            reply = session.step(packet)
            packets.append(packet)
            replies.append(list(reply))
            if packet==[vm.OBJECTS] and reply[0]==vm.OK:
                table = read_catalog(reply)
                preds,pointers = weights(context,position,table)
                passes += 1
    return dict(packets=packets,receipts=replies,calls=calls,corrections=interventions,
                stops=stops,completed=stops==len(parts),passes=passes)


def corpus_audit():
    study,final = fx.training(),fx.evaluation()
    assert {r.effects for r in final}.isdisjoint({r.effects for r in study})
    assert {r.prompt for r in final}.isdisjoint({r.prompt for r in study})
    assert {r.seed for r in final}.isdisjoint({r.seed for r in study})
    payloads = {f["content"] for t in study for group in fx.files(t) for f in group}
    assert not payloads.intersection(f["content"] for t in final for group in fx.files(t) for f in group)
    indep = {clause for t in final if t.cohort=="independent" for clause in t.prompt.split("; then ")}
    assert not indep.intersection(clause for t in study for clause in t.prompt.split("; then "))
    unique_layouts = {t.seed:t for t in final}.values()
    return dict(train= len(study),test=len(final),test_layouts=len(unique_layouts),
                full_prompt_overlap=0,pair_overlap=0,layout_overlap=0,payload_overlap=0,
                independent_clause_overlap=0,distinct_slot_permutations=len({tuple(fx.slots(t)) for t in unique_layouts}),
                slots_by_effect={name:dict(sorted(Counter(fx.slots(t)[k] for t in unique_layouts).items()))
                                 for k,name in enumerate(fx.EFFECTS)})


def verify_run(folder):
    with gzip.open(folder/"records.json.gz","rt") as source:
        recorded = json.load(source)
    model = {}
    for mode in ("inline","memory"):
        model[mode] = Decoder()
        model[mode].load_state_dict(load_file(str(folder/(mode+".safetensors"))))
        model[mode].eval()
    bank = {}
    def check_fields(g,ref):
        assert all(g[k]==ref[k] for k in g), "fresh CPU fields, outputs or observations differ"
    for k,(t,old) in enumerate(zip(fx.helper_trials(),recorded["helpers"],strict=True)):
        device = fx.device(t,{})
        g = generate(model["inline"],t.prompt,device,False)
        check_fields(g,old["generation"])
        score = fx.verify(t,device)
        assert score==old["verification"]
        p = g["packets"]
        valid_export = (p[:1]==[[vm.BEGIN,vm.FILE,vm.VOID]] and len(p)>=4
                        and p[-2:]==[[vm.SAVE,16,0],[vm.ACTIVATE,16,1]]
                        and all(x[0]==vm.APPEND and x[1] not in (vm.CALL,vm.ANY,vm.EACH_FILE) for x in p[1:-2]))
        qualifies = score["success"] and valid_export and g["completed"] and all(r[0]==vm.OK for r in g["receipts"])
        assert qualifies==old["accepted"]
        if qualifies:
            bank[k] = p[:-1]
    result = {"helpers":len(bank),"conditions":{}}
    for mode in ("inline","memory","oracle"):
        count = Counter()
        for t,old in zip(fx.evaluation(),recorded["conditions"][mode],strict=True):
            s = fx.device(t,{} if mode=="inline" else bank)
            choice = [fx.slots(t)[k] for k in t.effects]
            if mode=="oracle":
                actual = generate(model["memory"],t.prompt,s,True,choice)
            else:
                # The API and call site have no label argument on either primary path.
                actual = generate(model[mode],t.prompt,s,mode=="memory")
            check_fields(actual,old["generation"])
            state = fx.verify(t,s)
            assert state==old["verification"]
            learned = actual["calls"]==[[n,x] for n,x in enumerate(choice)]
            pointer = ([c[-1] for c in actual["corrections"]]==choice) if mode=="oracle" else learned
            strict = (state["success"] and actual["completed"] and
                      (mode=="inline" or (installed_calls(s)==choice and pointer and all(k in bank for k in t.effects))))
            assert strict==old["composed"]
            count["strict"] += strict
            count["permissive_functional"] += state["success"]
            if mode != "inline":
                count["functional_with_all_calls_in_active_body"] += (
                    state["success"] and active_calls(s)==choice and all(k in bank for k in t.effects))
            count["correct_move_at_every_observation"] += all(x["locations"]==x["count"] for x in state["states"])
            count["correct_naming_at_every_observation"] += all(x["names"]==x["count"] for x in state["states"])
            count["all_payloads_preserved"] += all(x["preserved"]==x["count"] for x in state["states"])
            count["correct_future_events"] += sum(x["correct"] for x in state["states"][1:])
            count["events_dispatched"] += state["events"]
            count["requests"] += 1
        result["conditions"][mode] = dict(count)
    return result


def active_calls(session):
    image = vm.decode(session.dump())
    if not image.active:
        return []
    executable = vm.object_at(image,*image.active)
    return [instr[1] for instr in executable.code if instr[0]==vm.CALL]


def alternate_positive_control():
    """Valid noncanonical program should count functionally, with no fabricated memory-use credit."""
    # Add an identity operation to the generated-policy shape, then invoke a valid
    # pair of independent reference helpers. The runtime and path oracle accept it.
    t = fx.evaluation()[0]
    bank = fx.reference_bank()
    s = fx.device(t,bank)
    chunks = fx.teacher(t,True)
    p = sum(chunks,[])
    begin = p.index((vm.BEGIN,vm.FILE,vm.VOID))
    p[begin+1:begin+1] = [(vm.APPEND,vm.ARG),(vm.APPEND,vm.DROP)]
    fx.checked(s,p)
    assert fx.verify(t,s)["success"] and installed_calls(s) is None
    assert active_calls(s) == [fx.slots(t)[k] for k in t.effects]
    return True


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seeds",type=int,nargs="+",default=[42,91,137])
    p.add_argument("--metrics",type=Path)
    args=p.parse_args()
    torch.set_num_threads(1)
    results = {"corpus":corpus_audit(),"permissive_control":alternate_positive_control(),"seeds":{}}
    # Neither learned generation nor its deployment can call an offline teacher.
    with patch.object(fx,"teacher",side_effect=AssertionError("teacher consulted in inference")), patch.object(
            fx,"reference_bank",side_effect=AssertionError("reference library consulted in inference")):
        for seed in args.seeds:
            results["seeds"][seed] = verify_run(args.out/str(seed))
            print(seed,results["seeds"][seed],flush=True)
    if args.metrics:
        args.metrics.write_text(json.dumps(results,indent=2,sort_keys=True)+"\n")
