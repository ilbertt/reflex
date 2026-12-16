"""Synthetic-only admission, private opt-in and lease lifecycle tests."""
import json
from pathlib import Path
import tempfile
import sys
from unittest.mock import patch
from . import gpu, vault
from .app import ManagedSession
from .wire import Machine, ascii_words
from .guest.smoke import graph,transact
from .scope import scope_tests
from ..native_modality_v24.evaluate import act, Disabled


def check_lease():
    pods=[]
    def api(name,**args):
        if name=='list_gpu_types':
            return dict(gpus=[dict(id='NVIDIA A40',price=dict(secure=.59),availability='LOW')])
        if name=='list_pods':
            return dict(pods=pods)
        if name=='get_balance':
            return dict(balanceAmount=1,billingMode='PREPAID')
        if name=='create_pod':
            b=args['body']
            assert b['disk']==65 and b['ports']==['22/tcp'] and b['stopAt']
            pods.append(dict(b,id='synthetic'))
            return pods[0]
        if name=='get_pod':
            return dict(status='RUNNING',ssh=dict(direct={'host':'127.0.0.1'}))
        if name=='delete_pod':
            assert args['id']==pods.pop()['id']
            return {}
        raise AssertionError(name)
    with patch.object(gpu.shutil,'which',return_value='/usr/bin/ssh'),patch.object(gpu,'Cloud',return_value=api),patch.object(gpu,'SSH',Path(__file__)), \
         patch('builtins.input',return_value='START'),patch.object(gpu.time,'sleep'), \
         patch.object(gpu,'monitor',side_effect=ConnectionError('simulate failure')):
        try:
            gpu.start(10)
        except ConnectionError:
            pass
        else:
            raise AssertionError('missing failure')
        assert not pods and not gpu.LEASE.exists()


def main(elf):
    assert scope_tests()
    with tempfile.TemporaryDirectory() as work:
        root=Path(work)
        vault.HOME=gpu.HOME=root
        gpu.LEASE=root/'lease.json'
        check_lease()
        with vault.workspace('test') as path, Machine(elf,path) as m:
            transact(m,[[11,1001,1,*ascii_words('Reading',16)]]+graph(17,0,(1,1001)))
            s=ManagedSession(m,Disabled(),'private')
            import time
            cfg=dict(token='test',start=time.time(),end=time.time()+180,rate=.60,ready=True)
            gpu.save(cfg)
            s.bind(cfg)
            s.private_path=root/'record.jsonl'
            s.rating_path=root/'remaining'
            act(s,'connect')
            act(s,'ask',text='synthetic input')
            s.worker.join()
            act(s,'cancel')
            act(s,'rate',outcome='failed')
            assert not s.private_path.exists() and s.remaining==4
            act(s,'consent')
            act(s,'ask',text='second synthetic objective')
            s.worker.join()
            act(s,'cancel')
            act(s,'rate',outcome='partial')
            assert s.remaining==3 and s.private_path.stat().st_mode & 0o777==0o600
            assert json.loads(s.private_path.read_text().splitlines()[-1])['attempts'][0]['decisions']
            assert 'synthetic input' not in s.private_path.read_text()
            assert s.state()['connected'] and s.state()['gpu']['remaining']>0
            gpu.LEASE.unlink()
            assert not s.state()['connected'] and s.state()['gpu'] is None
        archive=root/'copy.raw'
        vault.copy(path,archive)
        vault.copy(archive,root/'second.raw',True)
        assert vault.digest(path)==vault.digest(root/'second.raw')
        with archive.open('r+b') as out:
            out.seek(800)
            out.write(b'X')
        try:
            vault.copy(archive,root/'bad.raw',True)
        except ValueError:
            pass
        else:
            raise AssertionError('accepted damaged archive')
        print('Lease cleanup simulation, private opt-in, scope and backups passed')


if __name__=='__main__':
    main(Path(sys.argv[1]))
