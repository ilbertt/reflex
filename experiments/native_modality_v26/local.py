"""Optional single-process Mac pilot. No downloads or accelerated-kernel claims."""
import argparse
import hashlib
import json
import resource
import threading
import time
from pathlib import Path

from .gs1_provider import GS1Provider, MODELS
from .service import binary

WEIGHT = "50f012dbbb44ace968e715a70a0af9aba4931620dfa94d89e517984ffbaca2a0"


def load(directory):
    import torch
    from gs1.inference.engine import Engine

    torch.set_num_threads(2)
    with (directory/"model.safetensors").open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != WEIGHT:
            raise ValueError("Wrong 0.8B checkpoint")
    start = time.perf_counter()
    engine = Engine.from_pretrained(directory, device="cpu", precision="fp32",
                                    mode="reference", local_files_only=True)
    return GS1Provider(engine), dict(model=MODELS["0.8B"][:2], identity=engine.identity,
                                    loading_s=time.perf_counter()-start)


def pilot(provider):
    from .decision import Decision
    from .events import choose_reaction
    workers = [{"handle":i, "status":"ready", "result":0} for i in [201,202]]
    for wanted in [202,201]:
        p = Decision(provider, threading.Event(), remaining=8)
        action = choose_reaction(p, f"On a timer give one execution quantum to worker {wanted}.",
                                 {"workers":workers, "capacity":1, "activity":"idle"},
                                 {"kind":"timer"})
        yield dict(target=wanted, op=action.op, handle=action.handle, trace=p.trace,
                   rss_max=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--port", type=int)
    parser.add_argument("--seconds", type=int, default=300)
    args = parser.parse_args()
    if not 1 <= args.seconds <= 900:
        parser.error("Use a bounded 1–900 s lease")
    with args.out.open("x") as stream:
        provider, metadata = load(args.directory)
        try:
            print(json.dumps(metadata), file=stream, flush=True)
            print("Loaded", metadata["loading_s"], flush=True)
            if args.port:
                with binary.Server(provider, args.port) as server:
                    timer = threading.Timer(args.seconds, server.shutdown)
                    timer.daemon = True
                    timer.start()
                    print("LOCAL-READY", flush=True)
                    try:
                        server.serve_forever()
                    finally:
                        timer.cancel()
            else:
                for sample in pilot(provider):
                    print(json.dumps(sample, allow_nan=False), file=stream, flush=True)
                    print("Decision", sample["target"], sample["op"], sample["handle"], flush=True)
        finally:
            provider.close()


if __name__ == "__main__":
    main()
