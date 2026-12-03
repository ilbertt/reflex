"""Re-execute all recorded native packets, verdicts and model-generated library objects."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

from . import corpus
from .controller_demo import live
from .storage import Storage


def identical(actual, expected, description):
    if actual != expected:
        raise ValueError(f"{description} failed independent replay")


def execute(session, generation):
    packets = generation["packets"]
    receipts = [list(session.step(tuple(p))) for p in packets]
    identical(receipts, generation["receipts"], "device receipts")
    identical(hashlib.sha256(session.dump()).hexdigest(), generation["final_image_sha256"], "stored image")
    if "lexical_tokens" in generation:
        # Regenerate assembly lines from the lexical output and compare the
        # successfully parsed prefix with each published storage packet.
        from .controller_codec import StorageAssembly
        asm, buffer, parsed = StorageAssembly(), [], []
        for token in generation["lexical_tokens"]:
            if token == 1:
                break
            if token != asm.index["\n"]:
                buffer.append(token)
                if len(buffer)>3:
                    break
                continue
            try:
                parsed.append(list(asm.parse(buffer)))
            except (ValueError, IndexError):
                break
            buffer = []
        identical(parsed[:len(packets)], packets, "assembly parser")
    else:
        identical(generation["parser_calls"], 0, "native text-path count")
    return generation


def replay(path):
    with gzip.open(path, "rt") as source:
        records = json.load(source)
    config = records["config"]
    library = {}
    lessons = corpus.memory_lessons()
    identical(len(lessons), len(records["helper_generation"]), "helper count")
    for (attr, prompt, expected), rec in zip(lessons, records["helper_generation"]):
        identical(prompt, rec["prompt"], "helper request")
        store, reference = Storage([]), Storage([])
        execute(store, rec)
        corpus.checked(reference, expected)
        accepted = rec["completed"] and store.dump() == reference.dump()
        identical(accepted, rec["accepted"], "helper export acceptance")
        if accepted:
            library[str(rec["slot"])] = rec["packets"]
    identical(library, records["library"], "generated memory bank")
    trials = n_packets = n_events = 0
    for key, rows in records["trials"].items():
        split, condition = key.split("/")
        cases = corpus.cases(split)
        identical([case.key for case in cases], [r["case"] for r in rows], "panel membership and order")
        for case, row in zip(cases, rows):
            learned = None if condition == "reference_library" else library
            session = corpus.build(case, memory=config["memory"], learned_library=learned)
            execute(session, row["generation"])
            score = corpus.verify(case, session)
            identical(score, row["execution"], "paths, bytes and events")
            trials += 1
            n_packets += len(row["generation"]["packets"])
            n_events += score["events"]
    demo = records.get("demo")
    if demo:
        outputs = iter((demo["first"]["generation"], demo["second"]["generation"]))
        proof = live(config["memory"], library, lambda case, store: execute(store, next(outputs)))
        # Early notebook records predate the durable-backend annotation and
        # can still be checked in their entirety against the mounted device.
        identical({k:proof[k] for k in demo}, demo, "two-stage live session")
    return dict(directory=str(path.parent.name), trials=trials, packets=n_packets, events=n_events,
                helpers=len(library), live_sessions=int(bool(demo)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    args = parser.parse_args()
    paths = []
    for path in args.paths:
        paths.extend(sorted(path.rglob("evaluation.json.gz")) if path.is_dir() else [path])
    if not paths:
        parser.error("no evaluation records found")
    for path in paths:
        print(json.dumps(replay(path)), flush=True)


if __name__ == "__main__":
    main()
