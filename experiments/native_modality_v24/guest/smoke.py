"""Boat-only binary transport, aborted transaction and restart checks on real QEMU."""
from contextlib import contextmanager
import json
from pathlib import Path
import socket
import struct
import sys
import tempfile
import time

from reflex.workspace import create,attach
from ...native_modality_v14.machine.transport import Terminal
from ...native_modality_v16.storage.crash import kill

HEADER=struct.Struct('<II')
MAGIC=0x34325852
QUERY=[0,0,0]


def frame(words):
    return HEADER.pack(MAGIC,len(words))+struct.pack(f'<{len(words)}i',*words)


def receive(channel):
    def exact(n):
        buf=bytearray()
        while len(buf)<n:
            part=channel.recv(n-len(buf))
            if not part:
                raise EOFError('guest closed binary channel')
            buf.extend(part)
        return buf
    magic,n=HEADER.unpack(exact(8))
    assert magic==MAGIC and 1<=n<=4096,(magic,n)
    return list(struct.unpack(f'<{n}i',exact(4*n)))


def request(channel,words,ok=True):
    channel.sendall(frame(words))
    reply=receive(channel)
    assert (reply[0]==0)==ok,(words[:3],reply[:14])
    return reply


@contextmanager
def boot(elf,disk):
    with tempfile.TemporaryDirectory() as work:
        path=f'{work}/com2.sock'
        t=attach(Terminal(elf,timeout=90),disk)
        t.command.extend(['-serial',f'unix:{path},server=on,wait=off'])
        assert t.command[t.command.index('-nic')+1]=='none'
        with t,socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as channel:
            channel.settimeout(10)
            channel.connect(path)
            yield channel,t


def title(word):
    return list(word.encode('ascii').ljust(24,b'\0'))


def exercise(elf,out):
    if not __debug__:
        raise RuntimeError('Assertions required')
    out.mkdir(parents=True,exist_ok=False)
    disk=create(out/'private.raw')
    # No command sent to COM2 may write a legacy generation.
    legacy=disk.read_bytes()[:1024*512]
    with boot(elf,disk) as (c,t):
        # Bad magic, zero, oversize, then a request split across five writes.
        c.sendall(b'bad'+HEADER.pack(MAGIC,0)+HEADER.pack(MAGIC,4097))
        q=frame(QUERY)
        for part in (q[:2],q[2:6],q[6:10],q[10:13],q[13:]):
            c.sendall(part)
            time.sleep(.005)
        first=receive(c)
        assert len(first)>=37 and first[:5]==[0]*5,first[:13]
        # Partial requests cannot trigger the kernel and expire in the poll loop.
        c.sendall(frame([1,0,80])[:-1])
        time.sleep(2.2)
        assert request(c,QUERY)[:13]==first[:13]
        request(c,[1,0,81])
        request(c,[10,0,81,*title('Draft')])
        request(c,[10,0,81,*title("Duplicate")],False)
        request(c,[10+256,0,81,*title("Revised")])
        request(c,[3,0,81])
        clear=request(c,QUERY)
        assert clear[1]==0 and clear[13:37]==first[13:37]
        request(c,[1,0,82])
        request(c,[10,0,82,*title('Crate')])
        request(c,[2,0,82])
        installed=request(c,QUERY)
        assert installed[1]>0 and installed[13:37]==title('Crate'),installed[:37]
        request(c,[1,0,83],False)
        request(c,[1,installed[1],84])
        request(c,[10,installed[1],84,*title('Interrupted')])
        kill(t)
    assert disk.read_bytes()[:1024*512]==legacy
    with boot(elf,disk) as (c,t):
        recovered=request(c,QUERY)
        assert recovered[1]==installed[1] and recovered[2]==0
        assert recovered[13:37]==title('Crate')
        request(c,[2,installed[1],84],False)
        assert request(c,QUERY)[13:37]==title('Crate')
    assert disk.read_bytes()[:1024*512]==legacy
    report=dict(boots=2,committed=installed[1],recovered=recovered[1],aborted=True,
                stale_rejected=True,legacy_prefix_unchanged=True,fragmented=True,
                malformed_headers=3,expired_partial=True,duplicate_rejected=True,interrupted=True)
    (out/'checks.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
    print(report,flush=True)


if __name__=='__main__':
    exercise(*map(Path,sys.argv[1:]))
