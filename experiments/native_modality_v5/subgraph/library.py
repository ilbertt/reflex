"""Recover and relocate only dependency-closed numerical objects from recorded learned programs."""
import hashlib
import random
import struct
from dataclasses import replace
from pathlib import Path
import numpy as np

from .. import suite
from ..event_abi import A, Op, T
from ..model_codec import SLOT, numeric_features
from ..suite_cases import stable


FIRST, LAST = 40, 219
FEATURES = 192


def descriptor(row):
    handle,rev,inp,out=map(int,row[:4])
    n=row[11]; pins=dict(zip(row[12:12+2*n:2],row[13:12+2*n:2]))
    i=12+2*n; count=row[i];i+=1
    nodes=[]
    for _ in range(count):
        size=row[i];i+=1
        nodes.append(list(map(int,row[i:i+size])));i+=size
    if i!=len(row):raise ValueError("trailing object descriptor words")
    return dict(slot=handle,revision=rev,inp=inp,out=out,pins=pins,nodes=nodes,meta=list(row[4:9]))


def decode_library(rows,roots):
    objects={};memo={};visiting=set()
    by_slot={r[0]:descriptor(r) for r in rows}
    def visit(slot):
        if slot in memo:return memo[slot]
        if slot in visiting:raise ValueError("cyclic graph cannot be relocated")
        visiting.add(slot)
        x=by_slot[slot];deps=[];nodes=[]
        h=hashlib.sha256()
        def words(ns):h.update(struct.pack("<"+"i"*len(ns),*map(int,ns)))
        words([x["inp"],x["out"],len(x["nodes"])])
        for j,source in enumerate(x["nodes"]):
            node=source.copy()
            pos=SLOT.get(node[0])
            if pos is not None and node[1+pos]:
                child=node[1+pos]
                if x["pins"][child]!=by_slot[child]["revision"]:raise ValueError("archived revision not visible in current catalogue")
                key=visit(child);deps.append([j,1+pos,key]);node[1+pos]=0
                h.update(bytes.fromhex(key))
            words([len(node),*node]);nodes.append(node)
        visiting.remove(slot)
        key=h.hexdigest()
        objects[key]=dict(inp=x["inp"],out=x["out"],nodes=nodes,deps=deps,meta=x["meta"])
        memo[slot]=key
        return key
    root_keys={slot:visit(slot) for slot in roots}
    return objects,root_keys


def import_objects(world,objects,permutation):
    if len(objects)>LAST-FIRST+1:raise ValueError("catalogue exceeds fixed address region")
    addresses=list(range(FIRST,LAST+1))
    random.Random(permutation^230931).shuffle(addresses)
    location=dict(zip(sorted(objects),addresses))
    seen=set()
    def install(key):
        if key in seen:return
        x=objects[key]
        body=[list(n) for n in x["nodes"]]
        for j,pos,child in x["deps"]:
            install(child)
            body[j][pos]=location[child]
        packets=[(A.BEGIN,x["inp"],x["out"]),*((A.ADD,*n) for n in body),(A.SAVE,location[key],0)]
        suite.apply(world,packets);seen.add(key)
    for k in sorted(objects):install(k)
    remapped,_=decode_library(world.catalog(),location.values())
    if objects!=remapped:raise ValueError("object import changed a numerical subgraph")
    return location


def world_for(c,objects):
    w=suite.setup(c)
    loc=import_objects(w,objects,c.seed)
    return w,loc


def features(rows,typed):
    """Treat flat bodies and dependency closures identically under random renumbering."""
    # DISCOVER presents every tensor; the artifact importer reserves this address interval.
    root_slots=sorted(r[0] for r in rows if FIRST<=r[0]<=LAST and r[2]==T.EVENT and r[3]==T.VOID)
    objects,roots=decode_library(rows,root_slots)
    matrix=np.zeros((len(root_slots),FEATURES),dtype=np.float32)
    def sequence(k,recursive):
        obj=objects[k]
        head=[-2,obj["inp"],obj["out"]]
        if recursive:head.extend(obj["meta"])
        for n in obj["nodes"]:head.extend([-3,len(n),*n])
        if recursive:
            for j,pos,child in obj["deps"]:head.extend([-4,j,pos,*sequence(child,True)])
        return head
    for i,slot in enumerate(root_slots):
        extended=sequence(roots[slot],typed)
        # Chunked hashing keeps deep dependencies visible after the first 256 words.
        vec=np.zeros(FEATURES,np.float32)
        for start in range(0,len(extended),240):vec+=numeric_features([start,*extended[start:start+240]],FEATURES)
        matrix[i]=vec/max(np.linalg.norm(vec),1.e-9)
    return root_slots,matrix


def harvest(model):
    from ..model_run import generate,guard
    objects={};donors={};records=[]
    with guard("direct"):
        for c in sorted(suite.cases("train"),key=lambda x:x.key):
            if c.prior is not None:continue
            w=suite.setup(c)
            g=generate(model,c.prompt,w,"direct")
            check=suite.verify(c,w)
            accepted=g["stopped"] and all(r[0]==0 for r in g["receipts"]) and check["success"]
            confirms=False; regs={}; reason=""
            if accepted:
                other=replace(c,seed=stable("training-only-recheck."+c.key))
                alt=suite.setup(other)
                suite.apply(alt,g["packets"])
                confirms=suite.verify(other,alt)["success"]
                registered=w.snapshot()["handlers"]
                if confirms and len(registered)==2:
                    try:
                        group,ids=decode_library(w.catalog(),[v[0] for v in registered.values()])
                        if not all(rev==w.snapshot()["revisions"][slot] for slot,rev in registered.values()):
                            raise ValueError("active historical version not visible")
                        regs={int(k):ids[v[0]] for k,v in sorted(registered.items())}
                        objects.update(group)
                        donors.setdefault(c.law,dict(case=c.key,registered=regs))
                    except (KeyError,ValueError) as err:reason=str(err)
            records.append(dict(case=c.key,law=c.law,prompt=c.prompt,generation=g,passed=check["success"],
                          fresh_confirmed=confirms,admitted=bool(regs),rejection=reason,registered=regs))
    return dict(objects=objects,donors=donors,records=records)
