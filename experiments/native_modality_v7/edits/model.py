"""Prompt-to-numeric edits and a transactional graph editor. No source templates."""
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file
from experiments.native_modality_v7.learning.model import language, hidden, observed_numbers

START, SET_CONST, END = 8, 9, 10


def node_features(program):
    """Encode outgoing def-use edges, operand roles and neighboring op/field kinds."""
    nodes = program.nodes
    uses = [[] for _ in range(len(nodes)+1)]
    for parent,node in enumerate(nodes,1):
        if node[0] > 2:
            for slot,arg in enumerate(node[1:],1):
                uses[arg].append((parent,slot))
    for slot,arg in enumerate(program.returns,1):
        uses[arg].append((0,slot))
    handles = [i for i,n in enumerate(nodes,1) if n[0]==1]
    bank = np.zeros((len(handles),256),np.float32)
    for i,handle in enumerate(handles):
        def add(*parts):
            value=0
            for part in parts:
                value=(value*131+part)%256
            bank[i,value]+=1
        for parent,slot in uses[handle]:
            if not parent:
                add(1,slot)
                continue
            op,*args = nodes[parent-1]
            add(2,op,slot)
            for position,sibling in enumerate(args,1):
                if position==slot:
                    continue
                other = nodes[sibling-1]
                add(3,op,slot,position,other[0],other[1] if other[0]==2 else 0)
            for follow,position in uses[parent]:
                add(4,op,slot,nodes[follow-1][0] if follow else 0,position)
    return handles,bank


def materialize(device, commands):
    """Check a numerical patch and construct a normal v7 transaction for full revalidation."""
    p = device.program
    if not p.revision or not 3<=len(commands)<=5 or commands[0]!=[START,p.revision] or commands[-1]!=[END]:
        return []
    nodes = [list(n) for n in p.nodes]
    seen = set()
    for command in commands[1:-1]:
        if len(command)!=3 or any(type(v) is not int for v in command):
            return []
        op,handle,value = command
        if (op!=SET_CONST or handle in seen or not 1<=handle<=len(nodes)
                or nodes[handle-1][0]!=1 or not -65535<=value<=65535):
            return []
        nodes[handle-1][1]=value
        seen.add(handle)
    event_handles = {k:h for h,k,_ in device.catalog()}
    return [[1,p.revision],*[[2,*map(int,n)] for n in nodes],[3,*map(int,p.returns)],
            *[[4,event_handles[k]] for k in p.events],[5]]


class Editor:
    def __init__(self, path):
        self.w = load_file(str(Path(path)/"editor.safetensors"))

    def addresses(self,program):
        handles, graph = node_features(program)
        if not handles:
            return []
        return [handles[j] for j in (graph @ self.w["nodes"]).argmax(axis=0)]

    def __call__(self,prompt,device):
        w = self.w
        x = hidden(language(prompt,1,w),w["projection"])
        outputs = (x @ w["intent"])[0]
        roles = list(outputs[:3] > .5)
        preferred = int(np.argmax(outputs[3:]))+1
        bank = observed_numbers(prompt)
        values = [preferred,None,None]
        if bank:
            rows = np.stack([r[1] for r in bank])
            x = np.maximum(0.,rows @ w["literal_proj"])
            scores = np.c_[x,np.ones(len(x),np.float32)] @ w["literal"]
            for i,j in enumerate(scores.argmax(axis=0),1):
                values[i] = bank[j][0]
        targets = self.addresses(device.program)
        if not targets:
            return []
        result = [[START,device.program.revision]]
        for enabled,handle,value in zip(roles,targets,values,strict=True):
            if enabled:
                if value is None:
                    return []
                result.append([SET_CONST,int(handle),int(value)])
        return [*result,[END]]
