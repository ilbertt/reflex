"""Interactive serial console. The guest consumes the human line and emits all decisions."""
import argparse
from pathlib import Path
import sys
import threading
from .machine.transport import Terminal


def run(image):
    with Terminal(image) as device:
        stopped=threading.Event()
        def display():
            while not stopped.is_set():
                try:
                    print(device._line(timeout=.5),flush=True)
                except TimeoutError:
                    continue
                except (EOFError,OSError,ValueError):
                    break
        reader=threading.Thread(target=display)
        reader.start()
        print("Reflex v8 ready. Enter a request, /inspect, or /quit.",flush=True)
        try:
            for line in sys.stdin:
                if line.rstrip("\r\n")=="/quit":
                    break
                try:
                    data=line.rstrip("\r\n").encode("ascii")
                except UnicodeEncodeError:
                    print("The guest accepts ASCII input.",file=sys.stderr)
                    continue
                device.process.stdin.write(data+b"\n")
        except KeyboardInterrupt:
            pass
        finally:
            stopped.set()
            reader.join(2)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("image",type=Path)
    run(p.parse_args().image)
