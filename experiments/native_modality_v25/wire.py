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

MAGIC=0x35325852
TYPES=('','number','text','date')
TOKENS=('','field','integer','carry','length','index','month','add','subtract','multiply',
        'divide','remainder','less','equal','greater','and','or','not','select','abs','negate','dup','return','result','year-month')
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
    if magic!=MAGIC or not 1<=n<=8192:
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
        raw=struct.pack(f'<{size//4}i',*take(size//4))
        return raw.rstrip(b'\0').decode('ascii')
    status,rev,tx,nc,nr,bits,created,invoked,modified,focus,month,undo=take(12)
    if not (0<=nc<=6 and 0<=nr<=256):
        raise ValueError('observation limits')
    title=string(24)
    columns=[]
    for j in range(nc):
        identity,kind=take(2)
        if kind not in (1,2,3) or identity<100:
            raise ValueError('invalid typed reference')
        columns.append(dict(id=identity,type=TYPES[kind],name=string(16)))
    selected=[c['id'] for j,c in enumerate(columns) if bits>>j&1]
    lookup={c['id']:c['name'] for c in columns}
    functions=[]
    alias=dict(result=None,red=False,size=1,position=0,event=0,modeCode=0,seed=0,
               cmp=0,threshold=0,ticks=0,period=1,timerError=0,program=[],tape=[])
    for j in range(4):
        (fid,revision,has,value,red,size,point,visible,event,period,mode,seed,cmp,
         threshold,steps,lowering,ticks,last,slot)=take(19)
        if slot!=j or not 0<=steps<=40 or (fid and not 10<=fid<=99):
            raise ValueError('invalid function')
        tape=[take(2) for _ in range(steps)]
        if not fid:
            continue
        if bits>>(6+j)&1:
            selected.append(fid)
        program=[]
        for op,arg in tape:
            if not 0<op<len(TOKENS):
                raise ValueError('invalid opcode')
            program.append(TOKENS[op]+(' '+lookup[arg] if op in (1,24) else f' {arg}' if op in (2,23) else ''))
        data=dict(result=value if has else None,red=bool(red),size=size,position=point,
                  event=event,modeCode=mode,seed=seed,cmp=cmp,threshold=threshold,
                  ticks=ticks,period=period,timerError=last,program=program,tape=tape)
        if fid==focus:
            alias=data
        functions.append(dict(id=fid,revision=revision,visible=bool(visible),lowering=lowering,
                              inputs=sorted({a for o,a in tape if o in (1,24)}),
                              dependencies=sorted({a for o,a in tape if o==23}),
                              output='i32',**data))
    rows=[]
    for _ in range(nr):
        row=[]
        for col in columns:
            x=string(16) if col['type']=='text' else take(1)[0]
            if col['type']=='date':
                x=date(x//10000,x//100%100,x%100).isoformat()
            row.append(x)
        rows.append(row)
    if pos!=len(w):
        raise ValueError('trailing response data')
    view=dict(revision=rev,tx=tx,columns=columns,rows=rows,title=title,preview=bool(tx),
              selected=selected,month=month,canUndo=bool(undo),functions=functions,
              lastCreated=created,lastInvoked=invoked,lastModified=modified,focus=focus,**alias)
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
    add(2,'container',s['focus'],['display'],[3,1])
    add(3,'string',s['title'],['replace'])
    add(4,'selection',s['selected'],['select'],s['selected'])
    for f in s['functions']:
        add(f['id'],'function',f,['inspect','invoke','replace','remove','subscribe','edit'],
            f['inputs']+f['dependencies'])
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
                work=self.exit.enter_context(tempfile.TemporaryDirectory(prefix='rx25-'))
                address=str(Path(work)/'live.sock')
                t=attach(Terminal(self.image,timeout=90),self.disk)
                t.command.extend(['-serial',f'unix:{address},server=on,wait=off'])
                self.terminal=self.exit.enter_context(t)
                self.socket=self.exit.enter_context(socket.socket(socket.AF_UNIX,socket.SOCK_STREAM))
                self.socket.settimeout(15)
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

    def diagnostics(self):
        names=('opcode','lba','stage','status','phase','reason','polls','cycles_ms',
               'elapsed_ms','max_gap_cycles','late_status','max_flush_us','flushes')
        with self.lock:
            self.socket.sendall(pack([9,0,0]))
            return dict(zip(names,response(self.socket),strict=True))
