"""Binary channel to Reflex Live. No host expression evaluation or installation."""
from contextlib import ExitStack
from datetime import date
from pathlib import Path
import socket
import struct
import tempfile
import threading
import time

from reflex.workspace import create,attach
from ..native_modality_v14.machine.transport import Terminal

MAGIC=0x34325852
TYPES=('','number','text','date')
TOKENS=('','field','integer','carry','length','index','month','add','subtract','multiply',
        'divide','remainder','less','equal','greater','and','or','not','select','abs','negate','dup','return')
ERRORS=('ok','invalid action or incomplete graph','stale revision or transaction','type',
        'bounds','fuel','checked overflow','call depth','allocation','divide by zero','storage unavailable')
MIN=-2**31
MAX=2**31-1


class Refused(ValueError):
    def __init__(self,status,view):
        self.status=status
        self.view=view
        super().__init__(ERRORS[status] if 0<=status<len(ERRORS) else 'unknown refusal')


def ascii_words(data,size):
    raw=data.encode('ascii')
    if len(raw)>size or any(c<32 or c>126 for c in raw):
        raise ValueError(f'Use up to {size} printable ASCII characters')
    return list(raw.ljust(size,b'\0'))


def pack(words):
    if not 1<=len(words)<=4096 or any(type(w) is not int or not MIN<=w<=MAX for w in words):
        raise ValueError('frame requires bounded signed words')
    return struct.pack('<II'+'i'*len(words),MAGIC,len(words),*words)


def recv_exact(sock,n):
    raw=bytearray()
    while len(raw)<n:
        part=sock.recv(n-len(raw))
        if not part:
            raise ConnectionError('machine disconnected')
        raw.extend(part)
    return raw


def response(sock):
    magic,n=struct.unpack('<II',recv_exact(sock,8))
    if magic!=MAGIC or not 1<=n<=4096:
        raise ValueError('invalid response envelope')
    return list(struct.unpack(f'<{n}i',recv_exact(sock,n*4)))


def unpack(w):
    pos=0
    def take(n):
        nonlocal pos
        if n<0 or pos+n>len(w):
            raise ValueError('truncated guest frame')
        pos+=n
        return w[pos-n:pos]
    def string(size):
        return bytes(take(size)).rstrip(b'\0').decode('ascii')
    status,rev,tx,nc,nr,bits,has,value,red,size,point,event,steps=take(13)
    if not (0<=nc<=6 and 0<=nr<=32 and 0<=steps<=40):
        raise ValueError('observation limits')
    title=string(24)
    columns=[]
    for j in range(nc):
        identity,kind=take(2)
        if kind not in (1,2,3) or identity<100:
            raise ValueError('invalid typed reference')
        columns.append(dict(id=identity,type=TYPES[kind],name=string(16)))
    rows=[take(nc) for _ in range(nr)]
    mode,seed,cmp,threshold,month,ticks,period,undo,last=take(9)
    tape=[take(2) for _ in range(steps)]
    lookup={c['id']:c['name'] for c in columns}
    program=[]
    for op,arg in tape:
        if not 0<op<len(TOKENS):
            raise ValueError('invalid opcode')
        program.append(TOKENS[op]+(' '+lookup[arg] if op==1 else f' {arg}' if op==2 else ''))
    for row in rows:
        for i,col in enumerate(columns):
            if col['type']=='text':
                row[i]=string(16)
            if col['type']=='date':
                x=row[i]
                row[i]=date(x//10000,x//100%100,x%100).isoformat()
    if pos!=len(w):
        raise ValueError('trailing response data')
    view=dict(revision=rev,tx=tx,columns=columns,rows=rows,title=title,preview=bool(tx),
              selected=[c['id'] for j,c in enumerate(columns) if bits>>j&1],
              result=value if has else None,red=bool(red),size=size,position=point,
              event=event,modeCode=mode,seed=seed,cmp=cmp,threshold=threshold,
              month=month,ticks=ticks,period=period,canUndo=bool(undo),timerError=last,
              program=program,tape=tape)
    if status:
        raise Refused(status,view)
    return view


def row_words(view,values):
    if len(values)!=len(view['columns']) or not values:
        raise ValueError('wrong number of fields')
    result=[]
    for col,x in zip(view['columns'],values):
        if col['type']=='text':
            result.extend(ascii_words(str(x),16))
        elif col['type']=='date':
            d=date.fromisoformat(str(x))
            result.append(d.year*10000+d.month*100+d.day)
        else:
            if type(x) not in (int,str):
                raise ValueError('integers required')
            result.append(int(x))
    return result


def describe(s):
    """Object directory derived solely from guest words. One global generation."""
    result={}
    def add(handle,kind,value,rights,links=()):
        result[handle]=dict(id=handle,type=kind,revision=s['revision'],permissions=rights,
                            dependencies=list(links),value=value)
    ids=[c['id'] for c in s['columns']]
    add(1,'table',len(s['rows']),['append','select','add field'],ids)
    add(2,'container',s['position'],['position'],[3,4,1])
    add(3,'string',s['title'],['replace'])
    add(4,'label',[s['size'],s['red']],['style','bind'],[5])
    add(5,'scalar',s['result'],['read'],[6])
    add(6,'function',[s['modeCode'],s['seed']],['invoke','replace','remove'],[7])
    add(7,'graph',s['tape'],['read','replace'],sorted({v for o,v in s['tape'] if o==1}))
    add(8,'subscription',s['event'],['subscribe','cancel'],[6,1,9])
    add(9,'timer',[s['period'],s['ticks']],['schedule','cancel'],[6])
    add(10,'state',s['revision'],['commit','undo'],[1,6,8])
    add(11,'selection',s['selected'],['select'],s['selected'])
    add(12,'button','Run',['invoke'],[6])
    for c in s['columns']:
        add(c['id'],'array:'+c['type'],c['name'],['read','select','rename'],[1])
    for i,r in enumerate(s['rows']):
        add(-1-i,'record',r,['read'],ids)
    return result


def delta(old,new,handles=None):
    scope=set(new)|set(old) if handles is None else set(handles)
    return {i:new.get(i) for i in sorted(scope)
            if {k:v for k,v in old.get(i,{}).items() if k!='revision'}!=
               {k:v for k,v in new.get(i,{}).items() if k!='revision'}}


class Machine:
    def __init__(self,image,disk,month=None):
        self.image=Path(image).resolve(strict=True)
        self.disk=Path(disk).absolute()
        self.month=month
        self.lock=threading.RLock()
        self.exit=ExitStack()
        self.elapsed=[]

    def request(self,words):
        with self.lock:
            start=time.monotonic_ns()
            self.socket.sendall(pack(words))
            raw=response(self.socket)
            self.elapsed.append((time.monotonic_ns()-start)/1e6)
            if len(self.elapsed)>4096:
                del self.elapsed[:2048]
            return unpack(raw)

    def state(self):
        return self.request([0,0,0])

    def start(self):
        with self.lock:
            if not self.disk.exists():
                create(self.disk)
            try:
                work=self.exit.enter_context(tempfile.TemporaryDirectory(prefix='rx24-'))
                address=str(Path(work)/'live.sock')
                t=attach(Terminal(self.image,timeout=90),self.disk)
                t.command.extend(['-serial',f'unix:{address},server=on,wait=off'])
                self.terminal=self.exit.enter_context(t)
                self.socket=self.exit.enter_context(socket.socket(socket.AF_UNIX,socket.SOCK_STREAM))
                self.socket.settimeout(8)
                self.socket.connect(address)
                s=self.state()
                today=date.today()
                return self.request([8,s['revision'],0,self.month or today.year*100+today.month])
            except BaseException:
                self.exit.close()
                raise

    def restart(self):
        with self.lock:
            self.close()
            return self.start()

    def close(self):
        with self.lock:
            self.exit.close()

    def __enter__(self):
        self.start()
        return self

    def __exit__(self,*_):
        self.close()
