"""Secondary constrained numerical decoding of unchanged raw primary logits."""
from .corpus import CLASS,MS,INT,MIB,EVENTREF,FIELD,INSPECT,SET,ADD,SUB,BIND,REJECT,STOP


def legal(op,field,obj,active):
    if (op==BIND)!=(field==4):return False
    if op in (ADD,SUB) and (field in (0,4) or not active & (1<<field)):return False
    kind,value,*_=obj
    if kind==FIELD:
        return 0<=value<5 and bool(active & (1<<value)) and (value==field or value in (1,2) and field in (1,2))
    if field==0:return kind==CLASS
    if field in (1,2):return kind==MS
    if field==3:return kind in (INT,MIB)
    return kind==EVENTREF


def decode(op,fields,ptr,objects,active):
    # Subtract row maxima for parameter/dependent heads. Each legal mutation still
    # needs a learned operator, field and candidate. No request text enters here.
    options=[]
    for slot in range(2):
        available=[]
        for kind in (INSPECT,SET,ADD,BIND,REJECT,SUB,STOP):
            if kind in (INSPECT,REJECT,STOP):
                if (kind==STOP)==(slot==1):
                    available.append((float(op[slot,kind]),(kind,0,-1)))
                continue
            for field in range(5):
                valid=[i for i,o in enumerate(objects) if legal(kind,field,o,active)]
                if not valid:continue
                j=max(valid,key=lambda k:ptr[slot,k])
                total=op[slot,kind]+(fields[slot,field]-max(fields[slot]))+(ptr[slot,j]-max(ptr[slot,:len(objects)]))
                available.append((float(total),(kind,field,j)))
        options.append(available)
    best=float("-inf");pair=[]
    for a,first in options[0]:
        for b,second in options[1]:
            if second[0]!=STOP and (first[0] in (INSPECT,REJECT) or first[1]==second[1]):continue
            if a+b>best:best=a+b;pair=[list(first)]+([list(second)] if second[0]!=STOP else [])
    return pair
