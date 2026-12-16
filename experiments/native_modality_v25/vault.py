"""Cold disk copies only. Never read or compute personal results on the host."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import os
from pathlib import Path
import re
import secrets
from reflex.workspace import SIZE, MARKER

HOME=Path.home()/'.reflex-personal'


def directory():
    HOME.mkdir(mode=0o700,parents=True,exist_ok=True)
    if HOME.is_symlink() or HOME.stat().st_uid!=os.getuid() or HOME.stat().st_mode & 0o077:
        raise ValueError(f'Expected an owner-only directory at {HOME}')


def digest(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size!=SIZE:
        raise ValueError('Expected one regular 4 MiB image')
    with path.open('rb') as f:
        if f.read(len(MARKER))!=MARKER:
            raise ValueError('Wrong disk marker')
        f.seek(0)
        return hashlib.file_digest(f,'sha256').hexdigest()


def copy(src,dst,check=False):
    sha=digest(src)
    receipt=Path(str(dst)+'.sha256')
    if check and Path(str(src)+'.sha256').read_text().strip()!=sha:
        raise ValueError('Backup checksum mismatch')
    with dst.open('xb') as f:
        os.fchmod(f.fileno(),0o600)
        f.write(src.read_bytes())
        f.flush()
        os.fsync(f.fileno())
    if digest(dst)!=sha:
        raise ValueError('Copy verification failed')
    if not check:
        with receipt.open('x') as out:
            out.write(sha+'\n')
            out.flush()
            os.fsync(out.fileno())
    return dst


@contextmanager
def lock(name):
    directory()
    if not re.fullmatch('[A-Za-z0-9_-]{1,48}',name):
        raise ValueError('Use 1–48 letters, digits, hyphens or underscores for the workspace')
    with (HOME/'.lock').open('a') as f:
        try:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError('Shut down the current guest before opening another disk') from None
        yield HOME/(name+'.raw')


def backup(disk):
    folder=HOME/'backups'
    folder.mkdir(mode=0o700,exist_ok=True)
    dst=folder/f'{disk.stem}-{secrets.token_hex(6)}.raw'
    print('Verified backup',copy(disk,dst),flush=True)


@contextmanager
def workspace(name,replay=False):
    with lock(name) as path:
        if replay:
            demo=HOME/'replays'
            demo.mkdir(mode=0o700,exist_ok=True)
            yield demo/(secrets.token_hex(8)+'.raw')
            return
        if path.exists():
            backup(path)
        yield path
        if path.exists():
            backup(path)


def main(argv):
    p=argparse.ArgumentParser(description='Manage closed disks. Imports always need a new name.')
    p.add_argument('action',choices=['list','backup','export','import','delete'])
    p.add_argument('name',nargs='?',default='personal')
    p.add_argument('file',nargs='?',type=Path)
    a=p.parse_args(argv)
    with lock(a.name) as disk:
        if a.action=='list':
            for item in sorted(HOME.glob('*.raw')):
                print(item.stem)
        elif a.action in ('export','import'):
            if not a.file:
                p.error('Supply a file path for the verified copy')
            print(copy(disk,a.file) if a.action=='export' else copy(a.file,disk,True))
        elif a.action=='backup':
            backup(disk)
        elif input(f'Type {a.name} to remove this workspace but keep backups: ')==a.name:
            backup(disk)
            disk.unlink()
