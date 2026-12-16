"""Bridge exactly one private Boat TCP client to a disconnected QEMU serial port."""
from contextlib import contextmanager
import argparse
from pathlib import Path
import shutil
import socket
import struct
import subprocess
import threading
import time
from .wire import Machine,pack,recv_exact,response,unpack,Refused

RESTART=2147483647


def serve(image,disk,port):
    with socket.socket() as listener:
        listener.bind(('127.0.0.1',port))
        listener.listen(1)
        listener.settimeout(120)
        with Machine(image,disk) as guest:
            conn,_=listener.accept()
            with conn:
                conn.settimeout(900)
                while True:
                    try:
                        packet=response(conn)
                    except (OSError,ValueError):
                        return
                    if packet==[RESTART]:
                        guest.restart()
                        packet=[0,0,0]
                    guest.socket.sendall(pack(packet))
                    conn.sendall(pack(response(guest.socket)))


class Link:
    def __init__(self,conn):
        self.socket=conn
        self.elapsed=[]
        self.lock=threading.Lock()

    def request(self,words):
        with self.lock:
            start=time.monotonic_ns()
            self.socket.sendall(pack(words))
            raw=response(self.socket)
            self.elapsed.append((time.monotonic_ns()-start)/1e6)
            self.elapsed=self.elapsed[-1024:]
            return unpack(raw)

    def state(self):
        return self.request([0,0,0])

    def restart(self):
        return self.request([RESTART])


@contextmanager
def forwarded(box,boat,port,workspace):
    """No account mutation, machine creation or automatic resume."""
    if not boat:
        raise ValueError('Install Boat CLI or pass --boat-cli PATH')
    if not workspace.isascii() or not workspace.replace('-','').isalnum() or len(workspace)>40:
        raise ValueError('Use a short alphanumeric workspace name')
    root='/home/user/reflex'
    base=[boat,'--no-update']
    subprocess.run(base+['exec','--detach',box,'--','bash','-ec',
        'cd /home/user/reflex && exec python3 -m experiments.native_modality_v24.relay "$@"',
        'live',root+'/.runs/v24/reflex-v24.elf',root+'/.runs/v24/'+workspace+'.raw',str(port)],check=True)
    tunnel=subprocess.Popen(base+['forward',box,'--remote',str(port),'--local',str(port),'--bind','127.0.0.1'])
    try:
        until=time.monotonic()+80
        while time.monotonic()<until:
            if tunnel.poll() is not None:
                raise RuntimeError('Boat forwarding stopped')
            time.sleep(.5)
            try:
                conn=socket.create_connection(('127.0.0.1',port),timeout=4)
                conn.settimeout(60)
                link=Link(conn)
                link.state()
            except OSError:
                if 'conn' in locals():
                    conn.close()
                continue
            with conn:
                yield link
            return
        raise TimeoutError('No Reflex machine reply. Check the existing Boat workspace and disk name.')
    finally:
        tunnel.terminate()
        tunnel.wait(timeout=10)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('elf',type=Path)
    parser.add_argument('disk',type=Path)
    parser.add_argument('port',type=int)
    args=parser.parse_args()
    serve(args.elf,args.disk,args.port)
