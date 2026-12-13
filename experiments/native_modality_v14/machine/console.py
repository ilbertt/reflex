"""Line-oriented standalone terminal. The transport never interprets model requests."""
import argparse
from pathlib import Path
from .transport import Terminal, restore, save


def console(image):
    with Terminal(image) as t:
        print(t.transcript[0]["line"])
        print("Guest commands: /help. Transport commands: :save FILE, :open FILE, :quit")
        while True:
            try:
                line = input("reflex> ")
            except EOFError:
                return
            if line == ":quit":
                return
            if not line:
                continue
            if len(line)>1024 or not line.isascii() or not line.isprintable():
                print("Please enter 1 to 1024 printable ASCII characters.")
                continue
            try:
                if line.startswith(":save "):
                    path=Path(line[6:]).expanduser()
                    data=save(t)
                    with path.open("xb") as f:
                        f.write(data)
                    print(f"Saved {len(data)} bytes to {path}")
                elif line.startswith(":open "):
                    with Path(line[6:]).expanduser().open("rb") as f:
                        data=f.read(65537)
                    if not 4<=len(data)<=65536:
                        raise ValueError("invalid workspace size")
                    print(*restore(t,data),sep="\n")
                else:
                    print(*t.request(line),sep="\n")
            except (OSError,ValueError) as e:
                print(e)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image",required=True,type=Path)
    console(p.parse_args().image)
