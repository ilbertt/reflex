"""Loopback-only persistent score service. Forward privately over SSH."""
import argparse
import hmac
import json
import math
import os
import secrets
import socket
import socketserver
import struct
import threading
import time

def recv_exact(sock,n):
    buf=bytearray()
    while len(buf)<n:
        part=sock.recv(n-len(buf))
        if not part:
            raise ConnectionError('score channel closed')
        buf.extend(part)
    return buf

MODELS={'7b':('Qwen/Qwen2.5-Coder-7B-Instruct','c03e6d358207e414f1eca0bb1891e29f1db0e242'),
        '14b':('Qwen/Qwen2.5-Coder-14B-Instruct','aedcc2d42b622764e023cf882b6652e646b95671')}
# Input conditioning is data. Model response contains only numerical scores and IDs.
HEAD=struct.Struct('<IBQ')
META=struct.Struct('<iIIdI')
PAIR=struct.Struct('<if')


def token():
    value=os.environ.get('REFLEX_LIVE_KEY','')
    if not 32<=len(value)<=128 or not value.isascii():
        raise ValueError('Set REFLEX_LIVE_KEY to a fresh random session secret')
    return value.encode()


def send(sock,kind,key,data):
    if len(data)>65536:
        raise ValueError('conditioning too long')
    sock.sendall(HEAD.pack(len(data),kind,key)+data)


def receive(sock):
    n,kind,key=HEAD.unpack(recv_exact(sock,HEAD.size))
    if n>65536:
        raise ValueError('large packet')
    return kind,key,recv_exact(sock,n)


def scores(result):
    pairs=list(zip(result['ids'],result['scores'],strict=True))
    return META.pack(result['index'],result['prefill'],result['reused'],result['ms'],len(pairs))+b''.join(
        PAIR.pack(i,v) for i,v in pairs)


def parse_scores(raw,n):
    index,prefill,reused,ms,k=META.unpack_from(raw)
    if k!=n or not 1<=k<=26 or not 0<=index<k or len(raw)!=META.size+k*PAIR.size:
        raise ValueError('score dimensions')
    pairs=list(PAIR.iter_unpack(raw[META.size:]))
    ids=[i for i,v in pairs]
    vals=[v for i,v in pairs]
    if len(set(ids))!=k or min(ids)<0 or not all(math.isfinite(x) for x in [*vals,ms]) or index!=vals.index(max(vals)):
        raise ValueError('invalid numerical result')
    return dict(index=index,prefill=prefill,reused=reused,ms=ms,ids=ids,scores=vals)


class Remote:
    def __init__(self,port=8241):
        self.port=port
        self.secret=token()
        self.lock=threading.Lock()
        self.sock=None
        self.active=None

    def _open(self):
        sock=socket.create_connection(('127.0.0.1',self.port),timeout=4)
        sock.settimeout(45)
        sock.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
        try:
            send(sock,0,0,self.secret)
            if receive(sock)!=(0,0,b''):
                raise ConnectionError('authentication failed')
            return sock
        except BaseException:
            sock.close()
            raise

    def connect(self):
        with self.lock:
            if self.sock is None:
                self.sock=self._open()

    def cancel(self):
        with self.lock:
            active=self.active
            old=self.sock
            self.sock=self.active=None
        if old is not None:
            try:
                old.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            old.close()
        if active is not None:
            def stop():
                try:
                    with self._open() as conn:
                        send(conn,2,active,b'')
                except OSError:
                    pass
            threading.Thread(target=stop,daemon=True).start()

    def choose(self,messages,choices,cancelled):
        if cancelled.is_set():
            raise InterruptedError()
        self.connect()
        with self.lock:
            if cancelled.is_set():
                raise InterruptedError()
            if self.active is not None:
                raise RuntimeError('decision in flight')
            sock=self.sock
            key=self.active=secrets.randbits(63)+1
        start=time.monotonic_ns()
        try:
            send(sock,1,key,json.dumps([messages,choices],separators=(',',':')).encode())
            kind,reply,raw=receive(sock)
            if cancelled.is_set():
                raise InterruptedError()
            if reply!=key or kind!=3:
                raise ValueError('score refused or stale')
            result=parse_scores(raw,len(choices))
            result['roundtrip_ms']=(time.monotonic_ns()-start)/1e6
            return result
        except BaseException:
            with self.lock:
                if self.sock is sock:
                    self.sock=None
            sock.close()
            raise
        finally:
            with self.lock:
                if self.active==key:
                    self.active=None


class Handler(socketserver.BaseRequestHandler):
    def handle(self):
        sock=self.request
        sock.settimeout(5)
        try:
            kind,k,auth=receive(sock)
            if kind or k or not hmac.compare_digest(auth,self.server.secret):
                return
            send(sock,0,0,b'')
            sock.settimeout(900)
            while True:
                kind,k,raw=receive(sock)
                if kind==2:
                    with self.server.guard:
                        event=self.server.pending.get(k)
                        if event:
                            event.set()
                    return
                if kind!=1 or not k:
                    return
                messages,choices=json.loads(raw)
                if not isinstance(messages,list) or len(messages)>64 or not isinstance(choices,list):
                    return
                if any(not isinstance(m,dict) or set(m)!={'role','content'} or
                       m['role'] not in ('system','user','assistant') or not isinstance(m['content'],str)
                       for m in messages):
                    return
                event=threading.Event()
                with self.server.guard:
                    if k in self.server.pending or len(self.server.pending)>=4:
                        return
                    self.server.pending[k]=event
                try:
                    result=self.server.provider.choose(messages,choices,event)
                    if not event.is_set():
                        send(sock,3,k,scores(result))
                except (ValueError,RuntimeError,InterruptedError):
                    send(sock,4,k,b'')
                    return
                finally:
                    with self.server.guard:
                        self.server.pending.pop(k,None)
        except (OSError,ValueError,TypeError,KeyError,RecursionError):
            return


class Server(socketserver.ThreadingTCPServer):
    daemon_threads=True
    allow_reuse_address=True
    def __init__(self,provider,port):
        self.provider=provider
        self.secret=token()
        self.pending={}
        self.guard=threading.Lock()
        super().__init__(('127.0.0.1',port),Handler)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--model',choices=MODELS,required=True)
    parser.add_argument('--port',type=int,default=8241)
    parser.add_argument('--no-cache',action='store_true')
    a=parser.parse_args()
    token()
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from .provider import Provider
    name,revision=MODELS[a.model]
    tok=AutoTokenizer.from_pretrained(name,revision=revision,trust_remote_code=False)
    base=AutoModelForCausalLM.from_pretrained(name,revision=revision,trust_remote_code=False,
        torch_dtype=torch.bfloat16,attn_implementation='sdpa',device_map={'':0},
        use_safetensors=True).eval().requires_grad_(False)
    provider=Provider(base,tok)
    test=provider.numerics_test([dict(role='user',content='Select a data type for counting items.')],
                                ['Integer','Text','Date'])
    provider.use_cache=test['ok'] and not a.no_cache
    with Server(provider,a.port) as server:
        print(json.dumps(dict(model=MODELS[a.model],ready=True,cache=provider.use_cache,test=test)),flush=True)
        server.serve_forever()


if __name__=='__main__':
    main()
