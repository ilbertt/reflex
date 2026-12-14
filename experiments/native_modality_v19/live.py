"""Observations of numerical G18 drafts. No task cases, goals or learned state."""
from reflex.graph import inspect_graph, _ROLES, _SLOTS


def observations(actions):
    """Report lexical dominance, known memory aliases and explicit incoming ports.

    Memory regions carried from other blocks use symbolic identities. Dynamic
    liveness, call effects and alias equality are ultimately checked by R16.
    """
    info = inspect_graph(actions)
    if not isinstance(actions, (tuple,list)) or len(actions)>512:
        return info
    fn = block = None
    producers, calls, edges, params, live = [], [], [], {}, {}
    outgoing = [[], []]
    for pc, row in enumerate(actions):
        if not isinstance(row,(tuple,list)) or len(row)!=6 or not all(type(v) is int for v in row):
            break
        op,a,b,c,_,_ = row
        if not 1<=op<=25:
            break
        if op==22:
            fn, block = a, None
            calls.append(dict(function=fn,argument=b,returns=0))
            live = {}
            outgoing = [[],[]]
        if op==23:
            block = a
            params[fn,block] = []
            live = {}
            outgoing = [[],[]]
        roles = _ROLES[op]
        ports = [(j,live.get(row[j])) for j,r in enumerate(roles,1) if r in _SLOTS]
        if roles.startswith("D"):
            kind = (1 if op==1 else live.get(b,{}).get("type") if op==11 else c if op==16
                    else b if op==24 else 0)
            region = None
            if op==1 or (op==24 and fn==block==0):
                region = ["input"]
            elif op==24 and kind:
                region = ["param",fn,block,len(params.get((fn,block),[]))]
            elif op==16:
                region = ["allocation",pc]
            elif op==11:
                region = live.get(b,{}).get("region")
            node = dict(function=fn,block=block,handle=a,producer=pc,op=op,type=kind,
                        inputs=[[j,s["producer"] if s else None] for j,s in ports],
                        output=0,region=region)
            live[a] = node
            producers.append(node)
            if op==24:
                params.setdefault((fn,block),[]).append(pc)
        if op==17 and a in live:
            freed = live[a]["region"]
            if freed is not None:
                live = {k:v for k,v in live.items() if v["region"]!=freed}
        if op==25 and a in (0,1):
            outgoing[a].append(live.get(b,{}).get("producer"))
        if op in (14,15):
            for i,target in enumerate([a] if op==14 else [b,c]):
                edges.append(dict(function=fn,origin=block,target=target,edge=i,ports=outgoing[i]))
        if op in (13,14,15):
            live = {}
    # Cyclicity depends on reachability, not label order.
    for e in edges:
        e["parameters"] = params.get((e["function"],e["target"]),[])
        seen, pending = set(), [e["target"]]
        while pending:
            x=pending.pop()
            if x not in seen:
                seen.add(x)
                pending.extend(y["target"] for y in edges
                               if y["function"]==e["function"] and y["origin"]==x)
        e["loop_carried"] = e["origin"] in seen
    return dict(info,function=fn,block=block,producers=producers,dominators=list(live.values()),
                calls=calls,edges=edges,pending_ports=outgoing)


def number(rows):
    """Use definition order for local values. Name forward labels by first mention.

    Also return the inverse translation for post-generation prefix diagnostics.
    """
    out, tables = [], []
    funcs, labels, values = {0:0}, {0:0}, {}
    for original in rows:
        row=original.copy()
        op=row[0]
        if op==22:
            labels={0:0}
        if op in (22,23):
            values={}
        for i,role in enumerate(_ROLES[op],1):
            if role in 'DVSRLF':
                table = labels if role=='L' else funcs if role=='F' else values
                row[i]=table.setdefault(row[i],len(table))
        tables.append((values,labels,funcs))
        out.append(row)
    return out,tables


def original_ids(row,tables):
    row=row.copy()
    for i,role in enumerate(_ROLES[row[0]],1):
        if role in 'DVSRLF':
            mapping=tables[1 if role=='L' else 2 if role=='F' else 0]
            row[i]=next((k for k,v in mapping.items() if v==row[i]),-1)
    return row


class Scope:
    """Live index. One entry per externally addressable handle, reset per block."""
    def __init__(self):
        self.clear()

    def clear(self):
        self.at=[0]*32
        self.kind=[-1]*32
        self.region=[None]*32
        self.size=0

    def append(self,row,pc):
        op,a,b,c,_,_=row
        if op in (13,14,15,22,23):
            self.clear()
        if op==17 and 0<=a<32 and self.region[a] is not None:
            for i in range(32):
                if self.region[i]==self.region[a]:
                    self.kind[i]=-1
        if _ROLES[op].startswith("D") and 0<=a<32:
            kind=(1 if op==1 else self.kind[b] if op==11 and 0<=b<32 else
                  c if op==16 else b if op==24 else 0)
            self.kind[a]=kind if kind in (0,1,2) else -1
            self.region[a]=(self.region[b] if op==11 and 0<=b<32 else
                            -1 if op==1 else pc if kind else None)
            self.at[a]=pc
            self.size+=1
