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
from .relay import forwarded
from .service import Remote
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
    parser=argparse.ArgumentParser(description='Reflex Live • explicit connections only')
    parser.add_argument('--boat',default=os.getenv('REFLEX_BOAT'),help='Existing running, prepared Boat sandbox ID')
    parser.add_argument('--boat-cli',default=shutil.which('boat') or os.getenv('BOAT_CLI'))
    parser.add_argument('--image',type=Path,help='ELF to boot on the current emulation host')
    parser.add_argument('--workspace',default=None)
    parser.add_argument('--port',type=int,default=8424)
    parser.add_argument('--relay-port',type=int,default=8425)
    parser.add_argument('--model-port',type=int,help='Loopback endpoint of authorized SSH tunnel')
    parser.add_argument('--voice-model',type=Path)
    parser.add_argument('--no-open',action='store_true')
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--private-five',action='store_true')
    local=ROOT.parents[1]/'.runs/v24'
    group.add_argument('--replay',nargs='?',type=Path,const=local/'recording.json',
                       metavar='RECORDING',help='Use recorded numerical decisions, no model service')
    a=parser.parse_args()
    if not a.boat and not a.image and (local/'reflex-v24.elf').is_file():
        a.image=local/'reflex-v24.elf'
        if not (a.replay or a.model_port or a.workspace or a.private_five):
            a.replay=local/'recording.json'
    if not a.workspace:
        import secrets
        a.workspace='replay-'+secrets.token_hex(4) if a.replay else 'private-five' if a.private_five else 'personal'
    if a.image and '/' not in a.workspace:
        local.mkdir(parents=True,exist_ok=True)
        a.workspace=str(local/a.workspace)
    if bool(a.image)==bool(a.boat):
        parser.error('Choose an existing --boat ID or --image, or restore the offline demo first. No machine is provisioned.')
    if a.private_five and not a.model_port:
        parser.error('Private evaluation requires --model-port.')
    if a.replay and a.model_port:
        parser.error('Replay is offline. Omit --model-port.')
    if a.replay and not a.replay.is_file():
        parser.error('Recording does not exist.')
    voice=Voice(a.voice_model) if a.voice_model else None
    provider=Remote(a.model_port) if a.model_port else None
    mode='private' if a.private_five else 'replay' if a.replay else 'live' if provider else 'offline'
    machine=(forwarded(a.boat,a.boat_cli,a.relay_port,a.workspace) if a.boat else
             Machine(a.image,Path(a.workspace).with_suffix('.raw') if not a.workspace.endswith('.raw') else a.workspace))
    with machine as m,ThreadingHTTPServer(('127.0.0.1',a.port),Handler) as server:
        server.session=s=Session(m,provider,mode,a.replay)
        server.voice=voice
        server.host='127.0.0.1:'+str(server.server_port)
        if provider:
            s.act(dict(op='connect',revision=s.view['revision']))
        url='http://'+server.host+'/'
        print('Reflex Live',mode,url,flush=True)
        if not a.no_open:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            s.act(dict(op='shutdown'))
            if a.private_five:
                private=Path.home()/'.reflex-live'
                private.mkdir(mode=0o700,exist_ok=True)
                import secrets
                out=private/('private-'+secrets.token_hex(6)+'.json')
                with os.fdopen(os.open(out,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),'w') as stream:
                    json.dump(s.trace,stream)
                print('Private record',out)


if __name__=='__main__':
    main()
