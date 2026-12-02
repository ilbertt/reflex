"""Empty workbench around the transactional, capability-protected RABI kernel."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import struct
import time
from unittest.mock import patch

try:
    from . import paths
except ImportError:
    import paths

import kernel_adapter
from native_modality_v1.terminal import Session, TICKET
from kernel import OBS, Op, Status

EVENT = struct.Struct("<BHHB")
FONT_OFFSET = 0xF000
MIN_CAPACITY = 16
MAX_CAPACITY = 65536
PRIVATE = kernel_adapter._v0  # v1 routes this kernel instance to the numerical linker.

# Five-bit rows, top to bottom. ASCII letters and digits are data available to any guest.
# No glyph-recognition or application-specific draw routine runs in the frame worker.
GLYPHS = {
    "0":(14,17,19,21,25,17,14),"1":(4,12,4,4,4,4,14),"2":(14,17,1,2,4,8,31),
    "3":(30,1,1,14,1,1,30),"4":(2,6,10,18,31,2,2),"5":(31,16,16,30,1,1,30),
    "6":(14,16,16,30,17,17,14),"7":(31,1,2,4,8,8,8),"8":(14,17,17,14,17,17,14),
    "9":(14,17,17,15,1,1,14),"A":(14,17,17,31,17,17,17),"B":(30,17,17,30,17,17,30),
    "C":(15,16,16,16,16,16,15),"D":(30,17,17,17,17,17,30),"E":(31,16,16,30,16,16,31),
    "F":(31,16,16,30,16,16,16),"G":(15,16,16,19,17,17,15),"H":(17,17,17,31,17,17,17),
    "I":(14,4,4,4,4,4,14),"J":(7,2,2,2,2,18,12),"K":(17,18,20,24,20,18,17),
    "L":(16,16,16,16,16,16,31),"M":(17,27,21,21,17,17,17),"N":(17,25,21,19,17,17,17),
    "O":(14,17,17,17,17,17,14),"P":(30,17,17,30,16,16,16),"Q":(14,17,17,17,21,18,13),
    "R":(30,17,17,30,20,18,17),"S":(15,16,16,14,1,1,30),"T":(31,4,4,4,4,4,4),
    "U":(17,17,17,17,17,17,14),"V":(17,17,17,17,17,10,4),"W":(17,17,17,21,21,21,10),
    "X":(17,17,10,4,10,17,17),"Y":(17,17,10,4,4,4,4),"Z":(31,1,2,4,8,16,31),
}


def initial_memory(a,b,capacity):
    if not MIN_CAPACITY<=capacity<=MAX_CAPACITY:
        raise ValueError("arena capacity must be between 16 and 65536 bytes")
    if min(a,b)<0 or max(a,b)>0xffffffff:
        raise ValueError("input words must fit u32")
    data=bytearray(capacity)
    struct.pack_into("<II",data,0,a,b)
    if capacity>=FONT_OFFSET+1024:
        for glyph,rows in GLYPHS.items():
            off=FONT_OFFSET+8*ord(glyph)
            data[off:off+7]=bytes(rows)
    return bytes(data)


class EventKernel(PRIVATE.Kernel):
    """Atomically deliver an extended input event and commit one isolated frame."""
    def __init__(self,path):
        super().__init__(path)
        from workbench import volumes
        volumes.initialize(self)

    def apply(self, db, app, op, body):
        from workbench import volumes
        if op not in (Op.STEP,Op.VALIDATE_BLOCK,Op.PATCH_BLOCK):
            return super().apply(db,app,op,body)
        disk=volumes.mounted(db,app["id"])
        state=bytearray(app["state"])
        volumes.refresh(state,disk)
        if op==Op.STEP and len(body)==EVENT.size:
            keys,x,y,char=EVENT.unpack(body)
            PRIVATE.require(keys<32 and x<160 and y<120 and char<128)
            # Old v1 clients can still submit a one-byte key mask. This extension
            # requires a workbench's event mailbox in its allocated app arena.
            PRIVATE.require(len(state)>=16 and app["first"]==0 and app["extent"]>=16,PRIVATE.Status.DENIED)
            struct.pack_into("<II",state,8,160*y+x,char)
            body=bytes([keys])
        frame_app=dict(app)
        frame_app["state"]=bytes(state)
        # Parent executes in a separate worker; version, state, pixels, stack
        # and changed volume bytes publish in the same SQLite transaction.
        result=super().apply(db,frame_app,op,body)
        if op==Op.STEP:volumes.commit_frame(db,app["id"],disk)
        return result


@contextmanager
def no_text(engine):
    """Reject textual program decoding, assembly and conversion during model inference."""
    from evaluation.run import numeric_guard
    with numeric_guard(engine) as disabled:
        yield disabled


def observed_block_input(engine, words):
    """The numerical source block precedes the normal text and native response boundary."""
    from modeling import BEGIN
    original = engine.prompt_ids
    return patch.object(engine,"prompt_ids",lambda text:
                        [engine.vocab+BEGIN,*[engine.vocab+w for w in words]]+original(text))


def load_engine(backbone,adapter):
    if not backbone or not adapter:raise ValueError("fresh creation requires --backbone and --adapter")
    from modeling import load_for_inference
    with patch("modeling.semantic_spelling",side_effect=AssertionError("bundled numerical anchors required")):
        return load_for_inference(backbone,adapter,"native")


def json_file(path,record):
    path.write_text(json.dumps(record,indent=2)+"\n")


def sha(data):
    return hashlib.sha256(data).hexdigest()


class Workbench(Session):
    """One local workbench directory, with independent app capabilities and arenas."""
    def __init__(self,root):
        self.root=Path(root)
        self.root.mkdir(parents=True,exist_ok=True)
        self.store=EventKernel(self.root/"workbench.sqlite")
        self.ticket=None

    def tickets(self):
        return sorted(int(p.stem) for p in (self.root/"tickets").glob("*.ticket"))

    def open(self,app):
        if not isinstance(app,int) or app<1:raise ValueError("use a positive application number")
        return self.resume(self.root/"tickets"/f"{app}.ticket")

    def allocate_volume(self,size):
        from workbench import volumes
        ticket=volumes.create(self.store,size)
        key,_=volumes.TOKEN.unpack(ticket)
        dest=self.root/"volumes"
        dest.mkdir(exist_ok=True,mode=0o700)
        with os.fdopen(os.open(dest/f"{key}.ticket",os.O_EXCL|os.O_CREAT|os.O_WRONLY,0o600),"wb") as file:
            file.write(ticket)
        return key

    def volume_ticket(self,key):
        if type(key) is not int or key<1:raise ValueError("use a positive volume ID")
        return (self.root/"volumes"/f"{key}.ticket").read_bytes()

    def mount_volume(self,key,offset):
        from workbench import volumes
        return volumes.mount(self.store,self.ticket,self.request(Op.OBSERVE).version,self.volume_ticket(key),offset)

    def volume_snapshot(self,key):
        from workbench import volumes
        return volumes.read(self.store,self.volume_ticket(key))

    def create(self,engine,prompt,folder,*,a=1,b=3,capacity=65536,max_tokens=384):
        from evaluation.run import forward_counter
        if not prompt.strip():raise ValueError("empty application request")
        initial=initial_memory(a,b,capacity)
        folder=Path(folder)
        folder.mkdir(parents=True,exist_ok=True)
        if any(folder.iterdir()):raise ValueError("creation needs a fresh attempt directory")
        log=dict(prompt=prompt,source="fresh_native_model",installed=False,capacity=capacity,initial_a=a,initial_b=b)
        try:
            with no_text(engine) as disabled:
                with forward_counter(engine) as calls:
                    begin=time.perf_counter_ns()
                    generated,=engine.generate([prompt],max_tokens,constrained=True)
                    log["generation_wall_ns"]=time.perf_counter_ns()-begin
                if calls[0]!=generated["batch_passes"]:raise RuntimeError("transformer calls differ from decoder steps")
                if any(k in generated for k in ("source","raw")):raise ValueError("textual program output")
                log.update(generation=generated,forward_calls=calls[0],disabled_text_interfaces=disabled)
                words=generated["ids"]
                if generated["stop_reason"]!="commit" or any(type(w) is not int for w in words):
                    raise ValueError("native generation did not commit")
                captures=[]
                begin=time.perf_counter_ns()
                reply=kernel_adapter.install(self.store,words,arena=capacity,initial=initial,grant=(0,16),
                                             on_link=lambda *v:captures.append(v))
                log["install_ns"]=time.perf_counter_ns()-begin
                if reply.status!=Status.OK:raise ValueError("kernel refused installation: "+reply.status.name)
            stream,code,link=captures[0]
            self.ticket=TICKET.pack(reply.program,reply.body)
            tickets=self.root/"tickets"
            tickets.mkdir(exist_ok=True,mode=0o700)
            with os.fdopen(os.open(tickets/f"{reply.program}.ticket",os.O_EXCL|os.O_CREAT|os.O_WRONLY,0o600),"wb") as file:
                file.write(self.ticket)
            (folder/"program.bin").write_bytes(code)
            (folder/"program.rabi").write_bytes(stream)
            log.update(program=reply.program,version=reply.version,installed=True,link=link,
                       stream_sha256=sha(stream),code_sha256=sha(code))
            return reply.program
        except (ValueError,RuntimeError,OSError) as exc:
            log["error"]=str(exc)
            raise
        finally:
            json_file(folder/"generation.json",log)

    def patch_program(self,engine,handle,request,*,max_tokens=384):
        """Generate a candidate and splice only the block named by the caller."""
        from evaluation.run import forward_counter
        from native_path import wire
        before=self.request(Op.OBSERVE)
        if not 1<=handle<=wire.MAX_BLOCK:raise ValueError("invalid block handle")
        current=self.request(Op.GET_BLOCK,struct.pack("<H",handle),before.version).body
        observed=list(struct.unpack("<"+"H"*(len(current)//2),current))
        if len(observed)>512:raise ValueError("block exceeds the observed-prefix budget")
        receipt=dict(kind="fresh_native_model_block",handle=handle,request=request,applied=False,
                     prior_version=before.version,observed_block_ids=observed)
        try:
            with no_text(engine),forward_counter(engine) as calls:
                with observed_block_input(engine,observed):
                    generated,=engine.generate([request],max_tokens,constrained=True)
                receipt.update(generation=generated,forward_calls=calls[0])
                if ("source" in generated or "raw" in generated or generated["stop_reason"]!="commit"
                    or any(type(w) is not int for w in generated["ids"])):
                    raise ValueError("expected committed numerical program")
                stream=wire.from_symbols(generated["ids"])
                blocks=wire.split_blocks(stream)
                if handle not in blocks:raise ValueError("candidate omitted the requested block")
                if current==blocks[handle]:raise ValueError("candidate leaves the block unchanged")
                body=struct.pack("<H",handle)+blocks[handle]
                self.request(Op.VALIDATE_BLOCK,body,before.version)
                installed=self.request(Op.PATCH_BLOCK,body,before.version)
                receipt.update(applied=True,version=installed.version,replacement_hex=blocks[handle].hex())
        except (ValueError,RuntimeError) as e:
            receipt["error"]=str(e)
        return receipt

    def inputs(self,a,b):
        if min(a,b)<0 or max(a,b)>0xffffffff:raise ValueError("input words must fit u32")
        version=self.request(Op.OBSERVE).version
        return self.request(Op.WRITE,struct.pack("<HIII",1,0,a,b),version)

    def event(self,keys=0,x=0,y=0,char=0):
        if not (0<=keys<32 and 0<=x<160 and 0<=y<120 and 0<=char<128):raise ValueError("invalid input event")
        ver=self.request(Op.OBSERVE).version
        begin=time.perf_counter_ns()
        reply=self.request(Op.STEP,EVENT.pack(keys,x,y,char),ver)
        elapsed=time.perf_counter_ns()-begin
        frame,key,ended,*_=OBS.unpack(reply.body)
        return dict(frame=frame,keys=key,x=x,y=y,char=char,ended=ended,version=reply.version,step_ns=elapsed,
                    state_sha256=reply.body[-64:-32].hex(),pixel_sha256=reply.body[-32:].hex())

    def picture(self,path):
        from PIL import Image
        data=self.read(2,0,76800)
        Image.frombytes("RGB",(160,120),data,"raw","BGRX").save(path)
        return sha(data)

    def inspect(self):
        reply=self.request(Op.OBSERVE)
        a,b,index,char=struct.unpack("<IIII",self.read(1,0,16,reply.version))
        return dict(program=reply.program,version=reply.version,a=a,b=b,pointer=[index%160,index//160],char=char)

    def model_read(self,reader,request):
        from interactive.control import request_word
        with no_text(reader):
            return request_word(reader,self,request,operation="read")

    def personalize(self,binder,request,observation=None):
        from binding.runtime import Field, RequestScope, apply
        fields=[Field("a",0,bits=32,signed=False),Field("b",4,bits=32,signed=False)]
        scope=RequestScope(self,request,fields)
        if observation is not None and (not observation.get("ok") or observation.get("program")!=scope.program
                                        or observation.get("version")!=scope.version):
            raise ValueError("the observed application or revision changed")
        packet=binder.generate(scope)
        result=apply(self,scope,packet)
        return scope,packet,result
