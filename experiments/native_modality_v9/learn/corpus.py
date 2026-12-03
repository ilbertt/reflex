"""Offline verified update descriptions. Gold labels never enter a deployed forward pass."""
from itertools import product
import random

INSPECT,SET,ADD,BIND,REJECT,SUB,STOP=range(7)
PREFERRED,BATCH,DEADLINE,THRESHOLD,EVENT=range(5)
INT,MS,CLASS,EVENTREF,FIELD,POLICY,MIB,US=range(1,9)
CLASS_WORD={1:"interactive",2:"image",3:"indexing"}
EVENT_WORD={4:"worker failure",5:"user input",7:"cancellation"}
NOUN={BATCH:("batching floor","minimum batching delay","batch age","batching wait"),
      DEADLINE:("maximum wait","hard deadline","maximum delay","deadline"),
      THRESHOLD:("resource threshold","pressure cap","resource limit","pressure threshold")}
NUMS=(3,5,7,9,13,17,23,29,31,37,41,53,67,73,83,97,113,127)
SIGNS=(-1,1)


def row(name,text,targets,prior,**kw):
    return dict(id=name,group=name,prompt=text,prior=list(prior),target=targets,**kw)


def lawset(split):
    train=split=="train"
    rng=random.Random(532 if train else 941)
    rows=[]
    number=NUMS if train else (2,11,19,43,61,79,103,109)
    def prior(i):
        return [1+i%3,6+2*(i%4),71+3*(i%6)+(0 if train else 300),8+i%6,(4,5,7)[(i//2)%3]]
    def add(text,acts,tag="single",**kwargs):
        i=len(rows)
        old=prior(i)
        for a in acts:
            if a[0]==SUB and a[1] in (BATCH,DEADLINE):old[a[1]]=max(old[a[1]],a[2]+3)
        if not train:text="For my saved configuration: "+text
        rows.append(row(f"{split}-{i}",text,acts,old,cohort=tag,**kwargs))
    forms=range(4) if train else (0,1)
    for action,field,j in product((SET,ADD,SUB),(BATCH,DEADLINE,THRESHOLD),forms):
        for k in range(3 if train else 2):
            val=rng.choice(number)
            if action==SET and field==THRESHOLD and k==1:val=-val
            unit=" MiB" if field==THRESHOLD else " ms"
            mention=str(val)+unit
            if field!=THRESHOLD and val>0 and (k+j)%4==0:
                mention=f"{val/1000:g} seconds"
            noun=NOUN[field][j]
            style={SET:("Set the {n} to {x}.","Use {x} as the {n}.","Change the {n} to {x}.","Make {x} the new {n}."),
                   ADD:("Add {x} to the {n}.","Raise the {n} by {x}.","Increase the {n} by an additional {x}.","Extend the {n} by {x}."),
                   SUB:("Subtract {x} from the {n}.","Lower the {n} by {x}.","Decrease the {n} by {x}.","Reduce the {n} by {x}.")}[action][j]
            text=style.format(n=noun,x=mention)
            if k==2:
                text=f"The previous setting was {val+2}{unit}. "+text
            add(text,[[action,field,val]])
    for event,name in EVENT_WORD.items():
        for f in ("Wake also on {}.","Bind the extra event to {}.","Use {} as the additional wake event.",
                  "Replace the optional trigger with {}.","Subscribe to {} as the extra event."):
            add(f.format(name),[[BIND,EVENT,event]],"event")
    for cls,name in CLASS_WORD.items():
        for f in ("Prioritize {} work.","Put {} tasks first.","Make {} the preferred class.",
                  "Switch preference to {} jobs.","Promote {} jobs to highest priority."):
            add(f.format(name),[[SET,PREFERRED,cls]],"class")
    for i in range(46 if train else 10):
        f1,f2=rng.sample([PREFERRED,BATCH,DEADLINE,THRESHOLD,EVENT],2)
        pieces=[];acts=[]
        for f in (f1,f2):
            val=rng.choice(number)
            if f==PREFERRED:
                val=rng.choice(list(CLASS_WORD))
                pieces.append("prioritize "+CLASS_WORD[val]+" jobs")
            elif f==EVENT:
                val=rng.choice(list(EVENT_WORD))
                pieces.append("wake on "+EVENT_WORD[val])
            else:
                pieces.append("set the "+rng.choice(NOUN[f])+" to "+str(val)+(" MiB" if f==THRESHOLD else " ms"))
            acts.append([BIND if f==EVENT else SET,f,val])
        add(" and ".join(pieces).capitalize()+".",acts,"compound")
    for i in range(12 if train else 4):
        dest,src=((BATCH,DEADLINE),(DEADLINE,BATCH))[i%2]
        text=f"Set the {rng.choice(NOUN[dest])} equal to the current {rng.choice(NOUN[src])}."
        add(text,[[SET,dest,src,FIELD]],"reference")
    for text in ("Inspect the installed policy.","Show me the current settings.","What is installed?",
                 "Read the current policy fields.","Inspect the deadline.","Which job class has priority?"):
        add(text,[[INSPECT,0,0]],"inspect")
    for text in ("Improve everything.","Make it different.","Use a suitable deadline.","Adjust the window.",
                 "Set something to 40 ms.","Change the event, you decide.","Set the deadline.","Make this sensible."):
        add(text,[[REJECT,0,0]],"ambiguous")
    for i in range(27 if train else 9):
        val=rng.choice(number)
        cur=prior(len(rows))
        text=(f"If image jobs currently have priority, set the batch floor to {val} ms; "
              f"otherwise set the maximum wait to {val} ms.")
        field=BATCH if cur[0]==2 else DEADLINE
        add(text,[[SET,field,val]],"conditional",requires_inspection=True)
    # Negative prior limits would make legal subtraction a refusal on some rows.
    # Record the gold transaction itself and evaluate it through the very same bounds.
    return rows
