"""Play a saved binary application using the kernel's frame and read capabilities."""
import argparse
from pathlib import Path
import struct
import tempfile

from PIL import Image
from frame import PIXEL_BYTES
from kernel import Kernel, Op, Reply, Status, command, creation

class Player:
    def __init__(self, path, database):
        self.kernel = Kernel(database)
        ticket = self.request(creation(path.read_bytes()))
        self.program, self.cap = ticket.program, ticket.body

    def request(self, packet):
        result = Reply.unpack(self.kernel.dispatch(packet))
        if result.status != Status.OK:
            raise RuntimeError(result.status.name)
        self.version = result.version
        return result

    def step(self, keys):
        update = self.request(command(Op.STEP, self.program, self.cap, self.version, bytes([keys])))
        image = self.request(command(Op.READ, self.program, self.cap, self.version,
                                     struct.pack('<HII',2,0,PIXEL_BYTES))).body
        return Image.frombytes('RGB',(160,120),image,'raw','BGRX'), bool(update.body[5])

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stream', type=Path)
    parser.add_argument('--tape', help='headless input, two hexadecimal digits per frame')
    parser.add_argument('--png', type=Path, help='save last headless frame')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as work:
        player = Player(args.stream, Path(work)/'play.db')
        if args.tape is not None:
            keys = bytes.fromhex(args.tape)
            if not keys or max(keys) > 31:
                parser.error('tape must contain at least one five-bit key mask')
            for n,key in enumerate(keys, 1):
                image,ended=player.step(key)
                if ended:
                    break
            if args.png:
                image.save(args.png)
            print(f'{n} frames, revision {player.version}, ended={ended}')
            return
        import tkinter as tk
        from PIL import ImageTk
        window = tk.Tk()
        window.title(args.stream.parent.name+'  |  arrows to move, space for action')
        display = tk.Label(window)
        display.pack()
        held = set()
        bits = {'Left':1,'Right':2,'Up':4,'Down':8,'space':16}
        window.bind('<KeyPress>', lambda event: held.add(event.keysym))
        window.bind('<KeyRelease>', lambda event: held.discard(event.keysym))
        window.bind('<FocusOut>', lambda _: held.clear())
        window.bind('<Escape>', lambda _: window.destroy())
        def draw():
            image, ended = player.step(sum(bits.get(k,0) for k in held))
            display.image = ImageTk.PhotoImage(image.resize((640,480),Image.Resampling.NEAREST))
            display.configure(image=display.image)
            if not ended:
                window.after(1,draw)
        window.after(0,draw)
        window.mainloop()
if __name__ == '__main__':
    main()
