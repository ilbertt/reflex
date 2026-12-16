"""Explicit foreground lease. No model or cloud SDK required on the client."""
import argparse
from datetime import datetime, timezone
import fcntl
import getpass
import ipaddress
import json
import os
import re
import shutil
from pathlib import Path
import secrets
import signal
import subprocess as sp
import tarfile
import tempfile
import time
import urllib.request
from .vault import HOME, directory
from ..native_modality_v24.service import Remote

LEASE=HOME/'lease.json'
SSH=Path.home()/'.ssh/runpod_key'
RATE=.60
IMAGE='runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04'


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):
        raise RuntimeError('Refusing to forward credentials across HTTP redirects')


class Cloud:
    """Stateless Streamable HTTP client for the official RunPod MCP."""
    def __init__(self):
        self.headers={'Content-Type':'application/json','Accept':'application/json, text/event-stream'}
        key=os.getenv('RUNPOD_API_KEY') or getpass.getpass('RunPod API key (hidden, session only): ')
        if not key:
            raise ValueError('RunPod API key required for an explicit start')
        self.headers['Authorization']='Bearer '+key
        hello=self.request('initialize',dict(protocolVersion='2025-03-26',capabilities={},
                           clientInfo=dict(name='reflex-personal',version='25')))
        self.headers['MCP-Protocol-Version']=hello['protocolVersion']
        self.request('notifications/initialized',{},False)
        self.names={}
        params={}
        while True:
            result=self.request('tools/list',params)
            for item in result['tools']:
                name=re.sub(r'(?<!^)(?=[A-Z])','_',item['name']).lower().replace('-','_')
                self.names[name.removeprefix('runpod_')]=item['name']
            if not result.get('nextCursor'):
                break
            params={'cursor':result['nextCursor']}
        for name in ['list_gpu_types','get_balance','list_pods','create_pod','get_pod','delete_pod']:
            if name not in self.names:
                raise ValueError('RunPod MCP schema changed: '+name)

    def request(self,method,params,reply=True):
        payload=dict(jsonrpc='2.0',method=method,params=params)
        if reply:
            payload['id']=secrets.randbits(32)
        req=urllib.request.Request('https://mcp.runpod.io/',json.dumps(payload).encode(),self.headers)
        with urllib.request.build_opener(NoRedirect).open(req,timeout=35) as res:
            if res.headers.get('Mcp-Session-Id'):
                self.headers['Mcp-Session-Id']=res.headers['Mcp-Session-Id']
            if not reply:
                return
            if 'event-stream' in res.headers.get('Content-Type',''):
                msg={}
                for line in res:
                    if line.startswith(b'data:'):
                        msg=json.loads(line[5:])
                        if msg.get('id')==payload['id']:
                            break
            else:
                msg=json.load(res)
            if 'result' not in msg:
                raise RuntimeError('RunPod MCP refused '+method)
            return msg['result']

    def __call__(self,name,**args):
        r=self.request('tools/call',dict(name=self.names[name],arguments=args))
        if r.get('isError'):
            raise RuntimeError('RunPod refused '+name+' — check account access, balance and stock.')
        if name=='delete_pod':
            return {}
        return r.get('structuredContent') or json.loads(r['content'][0]['text'] or '{}')


def save(cfg):
    tmp=LEASE.with_suffix('.tmp')
    tmp.write_text(json.dumps(cfg))
    tmp.replace(LEASE)


def touch(cfg):
    (HOME/cfg['token']).touch()


def status(cfg):
    elapsed=max(0,time.time()-cfg['start'])
    return dict(hourly=cfg['rate'],elapsed=elapsed,remaining=max(0,(cfg['end']-time.time())*cfg['rate']/3600))


def current():
    if LEASE.exists():
        cfg=json.loads(LEASE.read_text())
        if cfg.get('ready') and time.time()<cfg['end']:
            return cfg


def serve(endpoint,cfg):
    """Same SSH bootstrap used for the integration pilot. Only two audited modules leave."""
    host=str(ipaddress.ip_address(endpoint['host']))
    command=['ssh','-i',str(SSH),'-p',str(int(endpoint['port'])),'-o','BatchMode=yes',
             '-o','IdentitiesOnly=yes','-o','ConnectTimeout=6','-o','ServerAliveInterval=15',
             '-o','StrictHostKeyChecking=accept-new','-o','UserKnownHostsFile='+str(HOME/'hosts'),
             '-o','ExitOnForwardFailure=yes','-L',f"127.0.0.1:{cfg['port']}:127.0.0.1:8241",'root@'+host]
    with tempfile.TemporaryFile() as temp:
        with tarfile.open(fileobj=temp,mode='w:gz') as archive:
            for file in ('provider.py','service.py'):
                name='experiments/native_modality_v24/'+file
                archive.add(Path(__file__).resolve().parents[2]/name,arcname=name)
            from io import BytesIO
            info=tarfile.TarInfo('session.key')
            info.mode=0o600
            info.size=len(cfg['key'])
            archive.addfile(info,BytesIO(cfg['key'].encode()))
        temp.seek(0)
        script="""set -eu; umask 077; mkdir -p /root/personal; cd /root/personal
tar xzf -
python -m pip install -q --disable-pip-version-check transformers==4.51.3 accelerate==1.6.0 huggingface-hub==0.36.2 safetensors
export REFLEX_LIVE_KEY="$(cat session.key)" HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DOWNLOAD_TIMEOUT=100 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
exec python -u -m experiments.native_modality_v24.service --model 14b --port 8241"""
        # Do not export the cloud API key to SSH.
        return sp.Popen(command+[script],stdin=temp,env={k:v for k,v in os.environ.items() if k!='RUNPOD_API_KEY'})


def monitor(cfg,endpoint):
    os.environ['REFLEX_LIVE_KEY']=cfg['key']
    proc=serve(endpoint,cfg)
    try:
        until=min(cfg['end'],time.time()+720)
        while time.time()<cfg['end'] and not (HOME/'stop').exists():
            if proc.poll() is not None:
                raise RuntimeError('SSH or model service stopped')
            if not cfg.get('ready'):
                if time.time()>until:
                    raise RuntimeError('Model loading deadline')
                remote=Remote(cfg['port'])
                try:
                    remote.connect()
                except OSError:
                    time.sleep(3)
                    continue
                finally:
                    remote.cancel()
                cfg['ready']=True
                touch(cfg)
                save(cfg)
                print('READY. In another terminal run ./reflex-live or ./reflex-live --personal-trial',flush=True)
            if time.time()-(HOME/cfg['token']).stat().st_mtime>600:
                print('Ten minutes without a request.')
                break
            time.sleep(1)
    finally:
        proc.terminate()
        try:
            proc.wait(8)
        except sp.TimeoutExpired:
            proc.kill()


def release(api,cfg):
    pods=api('list_pods')['pods']
    for pod in pods:
        if pod['name']==cfg['name'] and pod['id']==cfg.get('id',pod['id']):
            api('delete_pod',id=pod['id'])
    if any(p['name']==cfg['name'] for p in api('list_pods')['pods']):
        raise RuntimeError('Deletion not verified. Retry gpu stop and check RunPod console.')
    LEASE.unlink(missing_ok=True)
    (HOME/cfg['token']).unlink(missing_ok=True)
    print('RunPod deletion verified.')


def start(minutes):
    if LEASE.exists():
        raise ValueError('Run gpu stop before creating another lease')
    if not shutil.which('ssh'):
        raise ValueError('Install an OpenSSH client first')
    if not SSH.is_file():
        raise ValueError('Register ~/.ssh/runpod_key.pub with RunPod before first use')
    api=Cloud()
    cards=api('list_gpu_types',include=['AVAILABILITY'],product=['POD'],cloud='SECURE')['gpus']
    card=next(g for g in cards if g['id']=='NVIDIA A40')
    if card['availability']=='NONE' or not 0<float(card['price']['secure'])<=.59:
        raise ValueError('No Secure A40 available within the price ceiling')
    balance=api('get_balance')
    if api('list_pods')['pods'] or balance.get('billingMode')!='PREPAID' or balance['balanceAmount']<RATE*minutes/60:
        raise ValueError('Existing pods or insufficient prepaid balance')
    if input(f'One Secure A40, ~${RATE:.2f}/h including 65 GB temporary disk. Up to {minutes} min (~${RATE*minutes/60:.2f}). Type START: ')!='START':
        return
    now=time.time()
    cfg=dict(start=now,end=now+minutes*60,port=8241,key=secrets.token_hex(32),rate=RATE,
             name='reflex-personal-'+secrets.token_hex(8),token=secrets.token_hex(12))
    deadline=datetime.fromtimestamp(cfg['end'],timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    (HOME/'stop').unlink(missing_ok=True)
    save(cfg)
    try:
        p=api('create_pod',body=dict(name=cfg['name'],cloud='SECURE',gpu=dict(id=card['id'],count=1,
              minCudaVersion='12.4'),disk=65,image=IMAGE,ports=['22/tcp'],startSsh=True,startJupyter=False,stopAt=deadline))
        cfg['id']=p['id']
        save(cfg)
        while time.time()<min(now+360,cfg['end']) and not (HOME/'stop').exists():
            p=api('get_pod',id=cfg['id'])
            if p['status']=='RUNNING' and p['ssh']['direct']:
                time.sleep(4)
                monitor(cfg,p['ssh']['direct'])
                return
            time.sleep(5)
    finally:
        release(api,cfg)


def main(args):
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['start','status','stop'])
    p.add_argument('--minutes',type=int,default=30,choices=range(10,61),metavar='10..60')
    opts=p.parse_args(args)
    directory()
    if opts.action=='status':
        print(('Ready' if current() else 'Starting or expired'),status(json.loads(LEASE.read_text()))) if LEASE.exists() else print('No managed lease.')
        return
    if opts.action=='stop':
        (HOME/'stop').touch()
    with (HOME/'manager').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            if opts.action=='start':
                raise ValueError('Another manager is running') from None
            for _ in range(60):
                if not LEASE.exists():
                    print('Manager closed the lease.')
                    return
                time.sleep(1)
            raise RuntimeError('Check RunPod console. Stop not confirmed.')
        if opts.action=='stop':
            if LEASE.exists():
                release(Cloud(),json.loads(LEASE.read_text()))
            else:
                print('No managed lease.')
            return
        def stop(*_):
            (HOME/'stop').touch()
        signal.signal(signal.SIGHUP,stop)
        signal.signal(signal.SIGTERM,stop)
        start(opts.minutes)
