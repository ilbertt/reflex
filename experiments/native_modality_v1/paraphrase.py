"""Render another description of each existing training image without changing its target."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import tempfile

ROOT=Path(__file__).resolve().parent
COMMON=(" A and B mean the four-byte inputs at arena bytes 0 and 4. The clock reports milliseconds. "
        "Left, Right, Up, Down and Action have bit values 1, 2, 4, 8 and 16. Keep arithmetic to "
        "32 bits and present the 160 by 120 frame. Preserve pixels and bytes 0 through 95 of the arena "
        "except for the requested changes. Other arena space is available for temporary work.")
INPUT={"A":"input A","B":"input B","tick":"the millisecond clock","keys":"the current keyboard bit mask"}
BUTTON={1:"Left",2:"Right",3:"either horizontal arrow",4:"Up",8:"Down",16:"Action"}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def calculator(s):
    a,b=INPUT[s["left"]],INPUT[s["right"]]
    operation={"add":f"add {b} to {a}","sub":f"subtract {b} from {a}",
               "imul":f"multiply {a} by {b}","and":f"keep the bits set in both {a} and {b}",
               "or":f"keep the bits set in either {a} or {b}, including bits set in both",
               "xor":f"keep the bits set in exactly one of {a} and {b}"}[s["op"]]
    operation=operation[0].upper()+operation[1:]
    transform={"low_byte":"discard everything above the low eight bits",
               "mix":"take its exclusive OR with a copy shifted four bits to the right, with zeros entering from the left",
               "half":"divide it by two as an unsigned integer, rounding down",
               "negate":"subtract it from zero",
               "bits":"select bits numbered 3 through 7 and move that five-bit field down to bit zero"}[s["tr"]]
    return (f"I need a live numeric readout in the upper-left pixel. {operation}. "
            f"From that intermediate word, {transform}. Use the resulting full word as the pixel value.")


def reducer(s):
    rule={"odd":"the least significant bit is one","even":"the least significant bit is zero",
          "small":"its unsigned value is under 64","nonzero":"its value differs from zero",
          "bit3":"its bit with value 8 is set"}[s["pred"]]
    goal={"count":"count how many were selected","sum":"add the selected readings",
          "min":"find the smallest selected unsigned reading","max":"find the largest selected unsigned reading",
          "xor":"combine the selected readings by bitwise exclusive OR"}[s["reduce"]]
    initial="0xffffffff" if s["reduce"]=="min" else "0"
    return (f"There are {s['n']} consecutive unsigned readings, four bytes apiece, starting at arena byte 32. "
            f"Select a reading when {rule}. Please {goal} and put that number in the first pixel. "
            f"If the selection is empty, the pixel should contain {initial}.")


def event(s):
    key=BUTTON[s["mask"]]
    when={"press":"only when the masked bits change from zero to nonzero",
          "release":"only when they change from nonzero to zero",
          "held":"on each frame with any masked bit set",
          "idle":"on each frame with all masked bits clear"}[s["edge"]]
    fx={"up":"add one","down":"subtract one","flip":"invert every bit",
        "double_plus_one":"double the counter and add one",
        "mix_B":"replace the counter with its bitwise exclusive OR with input B"}[s["op"]]
    return (f"Make a keyboard-driven counter for {key}, using mask {s['mask']}. "
            f"Keep the counter in the four bytes at arena offset 16 and the last masked key bits at 20. "
            f"Update the counter {when}: {fx}. Save the current masked bits, even on a frame without "
            "an update. Display the current counter as the word in the top-left pixel.")


def tile(s):
    formula={"grid":"the bitwise exclusive OR of column and row","product":"column multiplied by row",
             "radius":"column squared plus row squared","triangle":"three times the bitwise AND of column and row",
             "diagonal":"column minus twice the row","sum":"column plus row"}[s["fun"]]
    palette={"bands":"Multiply the lowest two bits of that number by 0x335511 to obtain the pixel color.",
             "threshold":"Make the pixel 0xff8800 when bit 3 of that number is one and black when it is zero.",
             "gray":"Use the low byte of that number for each of the red, green and blue components, with a zero high byte."}
    return (f"Paint a mathematical pattern in the first sixteen columns and first eight rows. "
            f"Count both coordinates from zero. At each pixel, add {INPUT[s['phase']]} to {formula}. "
            f"{palette[s['palette']]}")


def particle(s):
    k=s["stride"]
    law={"gravity":f"increase velocity by {k}",
         "spring":f"accelerate by +{k} below position 16 or by -{k} at and above 16",
         "drag":f"reduce the magnitude of velocity by one toward zero if it is moving, then add {k}",
         "control":f"decrease velocity by {k} if Left is down and increase it by {k} if Right is down"}[s["law"]]
    limit={"wrap":"Crossing an end takes the dot around modulo 32.",
           "clamp":"Clip the position to the nearer endpoint on crossing, without changing velocity.",
           "bounce":"On crossing either endpoint, put the dot at that endpoint and reverse velocity."}[s["boundary"]]
    return ("Animate a single white dot along row zero, from x=0 through x=31. Read signed position "
            f"at arena byte 16 and signed velocity at byte 20. Clear the dot's old pixel, {law}, then add "
            f"the resulting velocity to the position. {limit} Save position and velocity and paint the new dot.")


def catch(s):
    trigger={"press":"Action has just gone from released to pressed",
             "held":"Action is currently down","on_target":"the frame is presented, regardless of the buttons"}[s["policy"]]
    score={"score":"add one to the score","toggle":"flip only the least significant score bit",
           "streak":"replace the score by twice the old score plus one"}[s["reward"]]
    return (f"Give me a little target game in the first sixteen pixels of the top row. The goal is at x={s['target']}. "
            "Clear the previous player cell. Left moves one place left, Right moves one place right and moving "
            "off either end wraps around. Draw the goal in red, then the player in green so the player wins any overlap. "
            f"When the player occupies the goal and {trigger}, {score}. Keep the position at arena byte 16, "
            "score at byte 20 and the last Action bit (0 or 16) at byte 24.")


RENDER={"word_calculator":calculator,"sample_reducer":reducer,"event_counter":event,
        "math_tile":tile,"rail_simulation":particle,"catch_game":catch}


def render(spec):
    """Only numeric/input semantics of a train row enter the language renderer."""
    return RENDER[spec["family"]](spec)+COMMON


def normalize(text):
    return " ".join(re.findall(r"\w+",text.casefold()))


def as_jsonl(rows):
    return "".join(json.dumps(r,separators=(",",":"))+"\n" for r in rows).encode()


def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        f.write(data)
    Path(f.name).replace(path)


def build(base,expansion,challenge,descriptions,train_only,combined):
    inputs={p.resolve() for p in (base,expansion,challenge)}
    outputs={p.resolve() for p in (descriptions,train_only,combined)}
    if len(outputs)!=3 or inputs & outputs:
        raise ValueError("use distinct output paths outside the source manifests")
    base_bytes,extra_bytes=base.read_bytes(),expansion.read_bytes()
    original=list(map(json.loads,base_bytes.splitlines()))
    extra=list(map(json.loads,extra_bytes.splitlines()))
    if any(r["split"]!="train" for r in extra):
        raise ValueError("expansion is not training-only")
    rows=original+extra
    train=[r for r in rows if r["split"]=="train"]
    if len({r["code_sha256"] for r in train})!=len(train):
        raise ValueError("duplicate training images in inputs")
    # Read comparison strings only for the exclusion check. Render never takes
    # an original, held-out or challenge request as an input.
    forbidden={normalize(r["prompt"]) for r in rows}
    forbidden.update(normalize(r["prompt"]) for r in map(json.loads,challenge.read_bytes().splitlines()))
    compact,alternate=[],[]
    for r in train:
        prompt=render(r["oracle"])
        normalized=normalize(prompt)
        if normalized in forbidden:
            raise ValueError(f"prompt collision for {r['id']}")
        forbidden.add(normalized)
        new_id="paraphrase."+r["id"]
        compact.append(dict(id=new_id,original_id=r["id"],split="train",family=r["family"],
                            code_sha256=r["code_sha256"],prompt=prompt))
        # Deliberately retain the exact executable, assembly, targets, oracle
        # and template group. Only the description and its provenance differ.
        alternate.append(dict(r,id=new_id,prompt=prompt,description_of=r["id"],
                              description_provenance="independent v1 train-only semantic renderer"))
    extras=as_jsonl(alternate)
    data=base_bytes+extra_bytes+extras
    write(descriptions,as_jsonl(compact))
    write(train_only,extras)
    write(combined,data)
    summary=dict(new_descriptions=len(alternate),new_programs=0,combined_rows=len(rows)+len(alternate),
                 splits=dict(Counter(r["split"] for r in rows+alternate)),
                 base_sha256=sha(base_bytes),expansion_sha256=sha(extra_bytes),
                 train_only_sha256=sha(extras),combined_sha256=sha(data),
                 family_descriptions=dict(Counter(r["family"] for r in alternate)))
    write(descriptions.with_suffix(".summary.json"),(json.dumps(summary,indent=2)+"\n").encode())
    return summary


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,default=ROOT/"dataset/verified.jsonl")
    p.add_argument("--expansion",type=Path,default=ROOT/"dataset/expansion.jsonl")
    p.add_argument("--challenge",type=Path,default=ROOT/"dataset/challenge.jsonl")
    p.add_argument("--descriptions",type=Path,default=ROOT/"dataset/paraphrases.jsonl")
    p.add_argument("--train-only",type=Path,default=ROOT/".runs/paraphrase-train.jsonl")
    p.add_argument("--out",type=Path,default=ROOT/".runs/paraphrased.jsonl")
    args=p.parse_args()
    print(json.dumps(build(args.base,args.expansion,args.challenge,args.descriptions,args.train_only,args.out),indent=2))
