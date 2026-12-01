"""Expand only original training templates and keep a byte-identical frozen evaluation set."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import re
import tempfile

import corpus as c

ROOT=Path(__file__).resolve().parent
QUOTAS=dict(word_calculator=18,sample_reducer=18,event_counter=14,
            rail_simulation=10,math_tile=12,catch_game=8)


def load(path):
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def semantic_key(spec):
    spec=spec.copy()
    if spec["family"]=="word_calculator" and spec["op"] in {"add","or","and","xor","imul"}:
        spec["left"],spec["right"]=sorted((spec["left"],spec["right"]))
    return json.dumps(spec,sort_keys=True)


def shape(assembly):
    return re.sub(r"(?<![a-z0-9_])(?:0x[0-9a-f]+|[0-9]+)(?![a-z0-9_])","K",assembly)


def signature(spec):
    """Same exogenous observations shared across every original, challenge and candidate."""
    digest=hashlib.sha256()
    rng=random.Random(243378)
    for i in range(20):
        state=bytearray(65536)
        for off in range(0,96,4):
            c.put(state,off,rng.choice([rng.randrange(1,63),rng.randrange(64,2048),rng.getrandbits(32)]))
        if i%4==0:
            for n in range(16):
                c.put(state,32+4*n,n+1)
        elif i%4==1:
            for n in range(16):
                c.put(state,32+4*n,40-n)
        c.put(state,16,i%16)
        c.put(state,20,-7 if i%2 else 7)
        c.put(state,24,0)
        pixels=bytearray(76800)
        for key in (0,31,31,0,1,1,0,2,2,0,4,4,0,8,8,0,16,16,0):
            c.expected(spec,state,pixels,rng.randrange(8192),key)
            digest.update(state[:96])
            digest.update(pixels)
    return digest.hexdigest()


def variant(parent, tag, spec, text, replacements):
    src=parent["assembly"].splitlines()
    for i,line in enumerate(src):
        src[i]=replacements.get(line,line)
    return dict(id="expansion."+parent["template"]+"."+tag,family=parent["family"],
                template=parent["template"],template_group=parent["template_group"],split="train",
                prompt=text+c.CONTRACT,oracle=spec,assembly="\n".join(src)+"\n",
                parent_training_id=parent["id"])


def options(parent):
    base=parent["oracle"]
    fam=parent["family"]
    if fam=="word_calculator":
        op,tr=base["op"],base["tr"]
        end={"low_byte":"mask off all but the low byte","mix":"XOR that result with its unsigned four-bit right shift",
             "half":"halve the unsigned result, discarding the remainder","negate":"take the two's complement",
             "bits":"extract the five bits starting at bit three"}[tr]
        symbols={"add":"+","sub":"−","and":"AND","or":"OR","xor":"XOR","imul":"×"}
        for l,r in [("keys","B"),("A","tick"),("B","keys"),("tick","keys"),("B","A"),("keys","A")]:
            changes={f"mov eax,{c.INPUTS[base['left']]}":f"mov eax,{c.INPUTS[l]}",
                     f"{op} eax,{c.INPUTS[base['right']]}":f"{op} eax,{c.INPUTS[r]}"}
            text=f"Put a diagnostic word at (0,0). Start with ({l} {symbols[op]} {r}), then {end}."
            yield variant(parent,l+r,dict(base,left=l,right=r),text,changes)
    elif fam=="sample_reducer":
        filters=dict(even="even",odd="odd",nonzero="nonzero",bit3="with bit 3 set",small="below 64")
        for n in (6,11,3,7,13,9,14,15,5,10,12):
            initial=0xffffffff if base["reduce"]=="min" else 0
            text=(f"Work over {n} unsigned 32-bit entries beginning at arena offset 32. "
                  f"Keep only entries {filters[base['pred']]}. Write their {base['reduce']} to pixel (0,0), "
                  f"using {initial} if there are no matches.")
            yield variant(parent,str(n),dict(base,n=n),text,
                          {f"cmp ecx,{base['n']}":f"cmp ecx,{n}"})
    elif fam=="event_counter":
        edge=dict(held="while held",press="on its rising edge",release="on its falling edge",idle="while released")
        fx=dict(up="increment it",down="decrement it",double_plus_one="replace it by twice its value plus one",
                flip="invert all of its bits",mix_B="XOR it with B")
        for key,mask in [("Right",2),("Up",4),("Left or Right",3)]:
            text=(f"Monitor {key} as one input mask. Treat a nonzero mask as active. {edge[base['edge']].capitalize()}, "
                  f"take the counter in arena word at byte 16 and {fx[base['op']]}. Persist the counter; store the "
                  f"current masked bits at byte 20 for the next frame and display the counter at (0,0).")
            yield variant(parent,str(mask),dict(base,mask=mask),text,
                          {f"and ecx,{base['mask']}":f"and ecx,{mask}"})
    elif fam=="math_tile":
        f=dict(grid="x XOR y",product="x times y",radius="x squared plus y squared",
               triangle="three times (x AND y)",diagonal="x minus twice y",sum="x plus y")
        p=dict(bands="multiply the low two bits by 0x335511",threshold="use orange 0xff8800 if bit 3 is set, otherwise zero",
               gray="repeat the low byte in all three RGB channels")
        text=(f"Render the upper-left 16×8 pixels. At (x,y) compute {f[base['fun']]}, offset it by B, "
              f"then {p[base['palette']]}.")
        yield variant(parent,"B",dict(base,phase="B"),text,{f"add eax,{c.INPUTS[base['phase']]}":"add eax,[rbp+4]"})
    elif fam=="rail_simulation":
        for k in (5,4,7,6):
            motion=dict(gravity=f"add {k} to velocity",drag=f"bring velocity one nearer zero, then add {k}",
                        spring=f"add {k} to velocity at positions below 16, otherwise subtract {k}",
                        control=f"subtract {k} on Left and add {k} on Right")
            borders=dict(wrap="wrap modulo 32",clamp="clamp to the rail",bounce="clamp to the rail and reverse velocity on crossing")
            text=(f"Move the white particle on the 0–31 rail along row zero. Signed position and velocity are stored "
                  f"at bytes 16 and 20. Erase the previous pixel, {motion[base['law']]}, then integrate one step. "
                  f"At the ends {borders[base['boundary']]}. Save both words and draw the particle.")
            changes={f"{op} ecx,{base['stride']}":f"{op} ecx,{k}" for op in ("add","sub")}
            yield variant(parent,str(k),dict(base,stride=k),text,changes)
    elif fam=="catch_game":
        for pos in (6,2,11,15,7):
            trigger=dict(press="on a new Action press",held="each frame Action is held",on_target="on every frame")
            reward=dict(score="increment the score",toggle="toggle the low score bit",streak="double the score and add one")
            text=(f"Use sixteen horizontal cells starting at (0,0). Erase the old player, move a cell with Left/Right "
                  f"and wrap at the ends. Draw target {pos} red, then player green. On that cell {trigger[base['policy']]}, "
                  f"{reward[base['reward']]}. Save player, score and current masked Action in arena words 16, 20 and 24 (byte offsets).")
            old=base["target"]
            yield variant(parent,str(pos),dict(base,target=pos),text,
                          {f"cmp eax,{old}":f"cmp eax,{pos}",f"mov dword [r15+{4*old}],0xff0000":f"mov dword [r15+{4*pos}],0xff0000"})


def generate(base_file,challenge_file,out):
    base,challenge=load(base_file),load(challenge_file)
    if len(challenge)!=6:
        raise ValueError("the six frozen hand-authored challenges are required")
    protected=base+challenge
    hashes={r["code_sha256"] for r in protected}
    semantics={semantic_key(r["oracle"]) for r in protected}
    prompts={r["prompt"] for r in protected}
    blocked_shapes={shape(r["assembly"]) for r in protected if r["split"]!="train"}
    protected_groups=defaultdict(list)
    for r in protected:
        protected_groups[signature(r["oracle"])].append(r["id"])
    signatures=set(protected_groups)
    originals=set(signatures)
    by_template=defaultdict(list)
    for row in base:
        if row["split"]=="train":
            by_template[row["template"]].append(row)
    skips=Counter()
    expanded=[]
    counts=Counter()
    for family,quota in QUOTAS.items():
        pools=[]
        for key,records in sorted(by_template.items()):
            if records[0]["family"]==family:
                options_for_group=list(options(records[0]))
                random.Random(key).shuffle(options_for_group)
                pools.append(options_for_group)
        while counts[family]<quota and any(pools):
            for pool in pools:
                if not pool or counts[family]>=quota:
                    continue
                candidate=pool.pop()
                spec=semantic_key(candidate["oracle"])
                if candidate["prompt"] in prompts or spec in semantics or shape(candidate["assembly"]) in blocked_shapes:
                    skips["reserved_prompt_spec_or_shape"]+=1
                    continue
                sig=signature(candidate["oracle"])
                if sig in signatures:
                    skips["matching_behavior_signature"]+=1
                    continue
                verified,error=c.compile_verify(candidate)
                if error:
                    raise ValueError(error)
                if verified["code_sha256"] in hashes:
                    skips["duplicate_machine_image"]+=1
                    continue
                verified.update(provenance="verified training-template expansion",behavior_sha256=sig)
                expanded.append(verified)
                counts[family]+=1
                prompts.add(verified["prompt"]);semantics.add(spec);hashes.add(verified["code_sha256"]);signatures.add(sig)
        if counts[family]!=quota:
            raise RuntimeError(f"unable to produce quota for {family}: {counts[family]}/{quota}")
    out.mkdir(parents=True,exist_ok=True)
    expansion=out/"expansion.jsonl"
    expansion.write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in expanded))
    audit=dict(rows=len(expanded),family_counts=dict(counts),represented_train_templates=len({r["template"] for r in expanded}),
               frozen_original_rows=len(base),frozen_challenges=len(challenge),combined_rows=len(expanded)+len(base),
               reserved_behavior_signatures=len(originals),unique_new_signatures=len(signatures-originals),
               reserved_probe_collisions=[v for v in protected_groups.values() if len(v)>1],
               behavioral_probe=dict(scenarios=20,frames_per_scenario=19),skips=dict(skips),
               base_sha256=c.digest(base_file.read_bytes()),challenge_sha256=c.digest(challenge_file.read_bytes()),
               expansion_sha256=c.digest(expansion.read_bytes()))
    (out/"expansion_audit.json").write_text(json.dumps(audit,indent=2)+"\n")
    return audit


def combine(base_file,expansion_file,out):
    if out.resolve() in (base_file.resolve(),expansion_file.resolve()):
        raise ValueError("combined output must be separate from the immutable inputs")
    audit=json.loads((expansion_file.parent/"expansion_audit.json").read_text())
    base,extras=base_file.read_bytes(),expansion_file.read_bytes()
    if c.digest(base)!=audit["base_sha256"] or c.digest(extras)!=audit["expansion_sha256"]:
        raise ValueError("combined input differs from verified manifests")
    groups={r["template_group"] for r in map(json.loads,base.splitlines()) if r["split"]=="train"}
    for r in map(json.loads,extras.splitlines()):
        if r["split"]!="train" or r["template_group"] not in groups:
            raise ValueError("row outside training groups")
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=out.parent,delete=False) as f:
        f.write(base);f.write(b"" if base.endswith(b"\n") else b"\n");f.write(extras)
    Path(f.name).replace(out)
    return dict(combined_rows=audit["combined_rows"],sha256=c.digest(out.read_bytes()))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("build","combine"))
    parser.add_argument("--base",type=Path,default=ROOT/"dataset/verified.jsonl")
    parser.add_argument("--challenge",type=Path,default=ROOT/"dataset/challenge.jsonl")
    parser.add_argument("--dataset-dir",type=Path,default=ROOT/"dataset")
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    if args.mode=="build":
        print(json.dumps(generate(args.base,args.challenge,args.dataset_dir),indent=2))
    else:
        if args.out is None:
            parser.error("--out is required for a combined manifest")
        print(json.dumps(combine(args.base,args.dataset_dir/"expansion.jsonl",args.out)))
