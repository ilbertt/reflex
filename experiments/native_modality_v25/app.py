"""Local-only Reflex Live control surface."""
import argparse
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import shutil
import threading
import wave
import webbrowser
from ..native_modality_v24.service import Remote
from . import vault, gpu
from .session import Session
from .wire import Machine

ROOT=Path(__file__).parent


class Voice:
    """Optional offline Vosk model. Never send audio to the score provider."""
    def __init__(self,folder):
        from vosk import Model,SetLogLevel
        SetLogLevel(-1)
        self.model=Model(str(folder))

    def text(self,data):
        from vosk import KaldiRecognizer
        with wave.open(io.BytesIO(data),'rb') as wav:
            if (wav.getframerate(),wav.getsampwidth(),wav.getnchannels())!=(16000,2,1):
                raise ValueError('Expected 16 kHz mono PCM16')
            recognizer=KaldiRecognizer(self.model,16000)
            chunks=[]
            while data:=wav.readframes(4000):
                if recognizer.AcceptWaveform(data):
                    chunks.append(json.loads(recognizer.Result())['text'])
            chunks.append(json.loads(recognizer.FinalResult())['text'])
            return ' '.join(x for x in chunks if x).strip()


class ManagedSession(Session):
    """Stop advertising a paid connection when its specific lease ends."""
    def bind(self,cfg):
        self.lease=cfg['token']
        self.gpu=lambda:gpu.status(cfg)
        self.touch=lambda:gpu.touch(cfg)

    def state(self):
        with self.guard:
            if self.provider is not None and (gpu.current() or {}).get('token')!=self.lease:
                self.connected=False
                self._stop()
                self.provider=None
                self.gpu=lambda: None
                self.note('system','Inference lease ended. Reopen this workspace for a new session.')
            return super().state()


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*_):
        pass

    def reply(self,obj,code=200,mime='application/json'):
        data=json.dumps(obj,allow_nan=False).encode() if mime=='application/json' else obj
        self.send_response(code)
        self.send_header('Content-Type',mime)
        self.send_header('Content-Length',str(len(data)))
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Cross-Origin-Resource-Policy','same-origin')
        self.send_header('Content-Security-Policy',"default-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
        self.end_headers()
        self.wfile.write(data)

    def allowed(self):
        return self.headers.get('Host')==self.server.host

    def do_GET(self):
        if not self.allowed():
            return self.reply({},403)
        if self.path=='/state':
            try:
                return self.reply(self.server.session.state())
            except (OSError,ValueError):
                return self.reply(dict(ok=False,error='Guest state unavailable.'),503)
        pages={'/':('index.html','text/html; charset=utf-8'),'/live.css':('live.css','text/css'),
               '/live.js':('live.js','application/javascript')}
        if self.path not in pages:
            return self.reply({},404)
        name,mime=pages[self.path]
        self.reply((ROOT/'client'/name).read_bytes(),mime=mime)

    def do_POST(self):
        if not self.allowed() or self.headers.get('Origin')!='http://'+self.server.host:
            return self.reply({},403)
        try:
            self.connection.settimeout(60)
            length=int(self.headers.get('Content-Length','0'))
            if not 0<length<=(990000 if self.path=='/voice' else 8192):
                raise ValueError('Message length refused.')
            body=self.rfile.read(length)
            if self.path=='/voice':
                if self.server.voice is None:
                    raise ValueError('Launch with --voice-model pointing to a local Vosk model.')
                return self.reply(dict(text=self.server.voice.text(body)))
            if self.path!='/action' or self.headers.get_content_type()!='application/json':
                return self.reply({},404)
            obj=json.loads(body)
            if not isinstance(obj,dict):
                raise ValueError('Invalid request.')
            self.server.session.act(obj)
            self.reply(dict(ok=True))
            if obj['op']=='shutdown':
                self.server.shutdown()
        except (ValueError,TypeError,KeyError,RuntimeError,OSError,EOFError,wave.Error,RecursionError) as e:
            self.reply(dict(ok=False,error=str(e)[:200]),400)


def main():
    import sys, secrets
    os.umask(0o077)
    if sys.argv[1:2]==['gpu']:
        return gpu.main(sys.argv[2:])
    os.environ.pop('RUNPOD_API_KEY',None)
    if sys.argv[1:2]==['workspace']:
        return vault.main(sys.argv[2:])
    parser=argparse.ArgumentParser(description='Reflex Personal • no automatic provisioning')
    parser.add_argument('--image',type=Path)
    parser.add_argument('--workspace')
    parser.add_argument('--port',type=int,default=8424)
    parser.add_argument('--model-port',type=int,help='Explicit research port on loopback')
    parser.add_argument('--voice-model',type=Path)
    parser.add_argument('--no-open',action='store_true')
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--personal-trial',action='store_true')
    group.add_argument('--offline',action='store_true')
    cache=ROOT.parents[1]/'.runs/v25'
    group.add_argument('--replay',nargs='?',type=Path,const=cache/'recording.json')
    a=parser.parse_args()
    if not shutil.which('qemu-system-x86_64'):
        parser.error('Install QEMU first (brew install qemu).')
    if not a.image:
        a.image=cache/'reflex-v25.elf'
        if not a.image.is_file():
            parser.error('Run ./reflex-live setup to restore published media.')
        if (ROOT/'results/images.json').exists():
            import hashlib
            digest=hashlib.file_digest(a.image.open('rb'),'sha256').hexdigest()
            if digest not in (ROOT/'results/images.json').read_text():
                parser.error('Guest digest mismatch. Restore clean media with ./reflex-live setup.')
    if not a.image.is_file():
        parser.error('Guest image missing.')
    if a.replay and (not a.replay.is_file() or a.model_port):
        parser.error('Replay requires a recording and no inference.')
    cfg=None if a.replay or a.offline or a.model_port else gpu.current()
    if cfg:
        os.environ['REFLEX_LIVE_KEY']=cfg['key']
        a.model_port=cfg['port']
    if a.personal_trial and not a.model_port:
        parser.error('Start authorized inference first with ./reflex-live gpu start')
    if a.personal_trial and a.model_port and not cfg:
        parser.error('Private trials use the managed local guest and authorized service only.')
    provider=Remote(a.model_port) if a.model_port and not a.offline else None
    if not a.voice_model and (vault.HOME/'speech').is_dir():
        a.voice_model=vault.HOME/'speech'
    voice=Voice(a.voice_model) if a.voice_model else None
    mode='private' if a.personal_trial else 'replay' if a.replay else 'live' if provider else 'offline'
    name=a.workspace or ('trial' if a.personal_trial else 'personal')
    with vault.workspace(name,bool(a.replay)) as path, Machine(a.image,path) as m, \
            ThreadingHTTPServer(('127.0.0.1',a.port),Handler) as server:
        kind=ManagedSession if cfg else Session
        server.session=s=kind(m,provider,mode,a.replay)
        s.workspace=path.stem
        s.voice=bool(voice)
        if cfg:
            s.bind(cfg)
        if a.personal_trial:
            s.private_path=vault.HOME/('trial-'+secrets.token_hex(8)+'.jsonl')
            s.rating_path=vault.HOME/'remaining'
            if s.rating_path.exists():
                s.remaining=int(s.rating_path.read_text())
        server.voice=voice
        server.host='127.0.0.1:'+str(server.server_port)
        if provider:
            s.act(dict(op='connect',revision=s.view['revision']))
        url='http://'+server.host+'/'
        print('Reflex Personal',mode,url,path,flush=True)
        if not a.no_open:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            s.act(dict(op='shutdown'))
            if cfg:
                print('Disconnect is separate from billing. Stop with ./reflex-live gpu stop')


if __name__=='__main__':
    try:
        main()
    except (OSError,ValueError,RuntimeError,ImportError,TimeoutError) as e:
        raise SystemExit(f'Reflex could not continue. {e}. Check ./reflex-live gpu status or use --offline.')
