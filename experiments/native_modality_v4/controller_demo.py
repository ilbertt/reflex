"""A live, capability-scoped policy change on a persistent v3 kernel volume."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from . import corpus
from .storage import Storage


def kernel_at(path):
    abi = Path(__file__).resolve().parents[1] / "native_computational_abi"
    sys.path.insert(0, str(abi))
    from kernel import Kernel
    return Kernel(str(path))


def file_hashes(session):
    return {node["id"]: hashlib.sha256(node["content"]).hexdigest()
            for node in session.snapshot() if node["kind"] == "file"}


def process_events(path, ticket, phase):
    # This interpreter has no controller imports and no learned state. The
    # opaque ticket travels privately on stdin and never enters a receipt.
    session = Storage.reopen(kernel_at(path), ticket)
    a, b = corpus.demo_pair()
    all_arrivals = corpus.layout(a)[1]
    states = []
    for i in ((0,1) if phase == "before" else (2,3)):
        status = session.arrive(all_arrivals[i])
        audit = (corpus.audit_state(a, session, i+1) if phase == "before" else
                 corpus.audit_state(b, session, i+1, previous=a, previous_arrivals=2))
        states.append(dict(status=list(status), state=audit))
    neural_modules = sorted(set(sys.modules) & {"torch", "transformers", "safetensors"})
    if neural_modules:
        raise RuntimeError(f"unexpected neural imports in event worker: {neural_modules}")
    return states


def events_in_new_process(path, ticket, phase):
    proc = subprocess.run([sys.executable, "-m", "experiments.native_modality_v4.controller_demo",
                           str(path), phase], input=ticket, capture_output=True, check=True, timeout=30)
    return json.loads(proc.stdout)


def live(memory, library, action_source):
    """action_source emits neural numerical actions, or a separately labelled replay."""
    a, b = corpus.demo_pair()
    with tempfile.TemporaryDirectory(prefix="reflex-storage-demo-") as tmp:
        path = Path(tmp)/"kernel.sqlite"
        kernel = kernel_at(path)
        store = corpus.build(a, memory=memory, learned_library=library)
        ticket = store.mount(kernel)
        first_record = action_source(a, store)
        first = dict(case=a.key, prompt=a.prompt, cohort=a.cohort, law=a.law, layout_seed=a.seed,
                     execution=corpus.verify(a, store), generation=first_record)
        before_events = events_in_new_process(path, ticket, "before")
        store = Storage.reopen(kernel, ticket)
        original = file_hashes(store)
        second_record = action_source(b, store)
        second = dict(case=b.key, prompt=b.prompt, generation=second_record,
                      execution=corpus.verify(b, store, previous=a, previous_arrivals=2))
        kept = file_hashes(store) == original
        after_events = events_in_new_process(path, ticket, "after")
        store = Storage.reopen(kernel, ticket)
        before = hashlib.sha256(store.dump()).hexdigest()
        invalid = [[3,1,0], [4,5], [6,16,2]]
        refusals = [list(store.step(tuple(p))) for p in invalid]
        after = hashlib.sha256(store.dump()).hexdigest()
        return dict(first=first, second=second, preserved=kept,
                    first_arrivals=before_events, second_arrivals=after_events,
                    storage_backend="v3 capability-authorized SQLite volume",
                    independent_event_processes=2, event_worker_neural_modules=[],
                    invalid_candidate=dict(packets=invalid, receipts=refusals,
                                           before=before, after=after,
                                           rejected=refusals[-1][0]!=0 and before==after))


if __name__ == "__main__":
    if len(sys.argv)!=3 or sys.argv[2] not in ("before","after"):
        raise SystemExit("usage: controller_demo DATABASE before|after")
    print(json.dumps(process_events(sys.argv[1], sys.stdin.buffer.read(25), sys.argv[2])))
