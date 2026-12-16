"""Isolated text-mediated diagnostic. Never imported by the Live client or guest."""
import argparse
import json
import secrets
from pathlib import Path
import socketserver
import hmac
import threading
import time
from .service import Remote,Server,receive,send,MODELS


class DiagnosticHandler(socketserver.BaseRequestHandler):
    def handle(self):
        conn=self.request
        conn.settimeout(45)
        try:
            kind,k,auth=receive(conn)
            if kind or k or not hmac.compare_digest(auth,self.server.secret):
                return
            send(conn,0,0,b'')
            kind,k,raw=receive(conn)
            if kind!=5:
                return
            messages,choices=json.loads(raw)
            result=self.server.provider.invoke(messages,choices)
            send(conn,6,k,json.dumps(result).encode())
        except (ValueError,OSError,RuntimeError,TypeError):
            return


class Tool:
    def __init__(self):
        import torch
        from transformers import AutoModelForCausalLM,AutoTokenizer
        name,rev=MODELS['14b']
        self.model=AutoModelForCausalLM.from_pretrained(name,revision=rev,torch_dtype=torch.bfloat16,
                    attn_implementation='sdpa',device_map={'':0},use_safetensors=True).eval().requires_grad_(False)
        self.tok=AutoTokenizer.from_pretrained(name,revision=rev)
        self.lock=threading.Lock()

    def invoke(self,messages,choices):
        import torch
        if not 1<=len(choices)<=26:
            raise ValueError('choice count')
        messages[0]['content']=messages[0]['content'].split('Answer only')[0]+(
            'Call the choose tool exactly once. Return only a JSON object with the key choice and its integer value.')
        messages[-1]['content']+='\n'+'\n'.join(f'{i}: {c}' for i,c in enumerate(choices))
        messages[-1]['content']+='\nReply with {"choice": <zero-based integer>} only.'
        with self.lock,torch.inference_mode():
            start=time.monotonic_ns()
            ids=self.tok.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,return_tensors='pt')
            if ids.shape[1]>4096:
                raise ValueError('limit')
            ids=ids.to('cuda')
            result=self.model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),do_sample=False,
                max_new_tokens=18,pad_token_id=self.tok.eos_token_id,use_cache=True)
            out=result[0,ids.shape[1]:]
            text=self.tok.decode(out,skip_special_tokens=True)
            return dict(text=text,ms=(time.monotonic_ns()-start)/1e6,prefill=ids.shape[1],generated=len(out),reused=0)


class DiagnosticRemote(Remote):
    def choose(self,messages,choices,cancelled):
        if cancelled.is_set():
            raise InterruptedError()
        key=secrets.randbits(63)+1
        self.connect()
        with self.lock:
            conn=self.sock
            self.sock=None
        with conn:
            send(conn,5,key,json.dumps([messages,choices]).encode())
            kind,reply,raw=receive(conn)
        if cancelled.is_set():
            raise InterruptedError()
        if kind!=6 or reply!=key:
            raise ValueError('text baseline protocol')
        record=json.loads(raw)
        call=json.loads(record['text'])
        if type(call)!=dict or set(call)!={'choice'} or type(call['choice']) is not int:
            raise ValueError('invalid tool response')
        return dict(record,index=call['choice'])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=('serve','diagnose'))
    parser.add_argument('--port',type=int,default=8241)
    parser.add_argument('--elf',type=Path)
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    if args.stage=='serve':
        with Server(Tool(),args.port) as server:
            server.RequestHandlerClass=DiagnosticHandler
            print('Offline diagnostic ready',flush=True)
            server.serve_forever()
    else:
        from .evaluate import run_task,summarize,write,hashlib
        panel=Path(__file__).parent/'panel/frozen.json'
        args.out.mkdir()
        provider=DiagnosticRemote(args.port)
        results=[]
        for i,task in enumerate(json.loads(panel.read_bytes())):
            r=run_task(task,args.elf,args.out/f'case-{i:02}',provider)
            results.append(r)
            print(i,r['first'],r['complete'],flush=True)
            write(args.out/'metrics.json',dict(summarize(results),panel_sha256=hashlib.sha256(panel.read_bytes()).hexdigest()))
