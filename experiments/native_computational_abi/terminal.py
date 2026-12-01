"""Local developer terminal. All program reads, writes and frames use binary RCTL packets."""
import argparse
from pathlib import Path
import shlex
import struct

from kernel import Kernel, OBS, Op, Reply, Status, command, creation


def terminal(path):
    kernel = Kernel(path)
    ticket = None
    print("create STREAM [WRITABLE_START WRITABLE_BYTES] | open TICKET | save TICKET")
    print("step [KEYS] | observe | read REGION OFFSET SIZE | write OFFSET HEX | pixels FILE.bgrx")
    print("block HANDLE FILE | validate HANDLE FILE | patch HANDLE FILE | rollback | quit")
    while True:
        try:
            parts = shlex.split(input("reflex> "))
            if not parts:
                continue
            action, *args = parts
            if action == "quit":
                return
            if action == "create":
                grant = (0, 0) if len(args) == 1 else tuple(int(v, 0) for v in args[1:])
                response = Reply.unpack(kernel.dispatch(creation(Path(args[0]).read_bytes(), grant=grant)))
                if response.status == Status.OK:
                    ticket = struct.pack("<Q", response.program) + response.body
                print(response.status.name, "program", response.program, "version", response.version)
                continue
            if action == "open":
                data = Path(args[0]).read_bytes()
                if len(data) != 24:
                    raise ValueError("invalid ticket")
                ticket = data
                action = "observe"
            if ticket is None:
                raise ValueError("create or open a program first")
            if action == "save":
                import os
                with os.fdopen(os.open(args[0], os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as f:
                    f.write(ticket)
                continue
            pid = struct.unpack_from("<Q", ticket)[0]
            cap = ticket[8:]
            response = Reply.unpack(kernel.dispatch(command(Op.OBSERVE, pid, cap)))
            if response.status != Status.OK:
                print(response.status.name)
                continue
            if action != "observe":
                if action == "step":
                    op, body = Op.STEP, bytes([int(args[0], 0) if args else 0])
                elif action == "read":
                    op, body = Op.READ, struct.pack("<HII", *(int(n, 0) for n in args))
                elif action == "pixels":
                    op, body = Op.READ, struct.pack("<HII", 2, 0, 76800)
                elif action == "write":
                    op, body = Op.WRITE, struct.pack("<HI", 1, int(args[0], 0)) + bytes.fromhex(args[1])
                elif action == "block":
                    op, body = Op.GET_BLOCK, struct.pack("<H", int(args[0], 0))
                elif action in ("patch", "validate"):
                    op = Op.PATCH_BLOCK if action == "patch" else Op.VALIDATE_BLOCK
                    body = struct.pack("<H", int(args[0], 0)) + Path(args[1]).read_bytes()
                elif action == "rollback":
                    op, body = Op.ROLLBACK, b""
                else:
                    raise ValueError("unknown command")
                response = Reply.unpack(kernel.dispatch(command(op, pid, cap, response.version, body)))
            print(response.status.name, "version", response.version)
            if response.status == Status.OK and response.body:
                if action in ("pixels", "block"):
                    Path(args[-1]).write_bytes(response.body)
                elif action == "read":
                    print(response.body.hex(" "))
                else:
                    frame, keys, ended, *_ = OBS.unpack(response.body)
                    print("frame", frame, "keys", keys, "ended", bool(ended),
                          "pixels_sha256", response.body[-32:].hex())
        except (IndexError, ValueError, OSError, TypeError, struct.error) as error:
            print(error)
        except (EOFError, KeyboardInterrupt):
            return


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    terminal(parser.parse_args().database)
