"""Online greedy generation and deterministic execution receipts."""
import hashlib
import time

import numpy as np
import torch

from .controller_codec import (MAX_PACKETS, MAX_TEXT, Observation, PAD, STOP, WIDTH,
                               StorageAssembly, decode_packet, encode_packet, request_features)


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def generate(policy, prompt, session, lexical=False, feedback=False, *, oracle_calls=(),
             fault=False):
    """Only prompt and explicitly exposed numerical observations reach the policy."""
    device = next(policy.parameters()).device
    observation = Observation()
    assembly = StorageAssembly() if lexical else None
    record = dict(packets=[], receipts=[], interventions=[], lexical_tokens=[],
                  forward_passes=0, parser_calls=0, native_packets=0, completed=False)
    if not lexical:
        del record["lexical_tokens"]
    hidden = None
    previous = torch.zeros((1, 1, WIDTH), dtype=torch.long, device=device)
    line = []
    selected = 0
    oracle_calls = list(oracle_calls)
    synchronize(device)
    start = time.perf_counter()
    ctx = policy.language(torch.from_numpy(request_features(prompt)).to(device).unsqueeze(0))
    for _ in range(MAX_TEXT if lexical else MAX_PACKETS):
        response = torch.from_numpy(observation.feedback).to(device).view(1,1,-1)
        bank = torch.from_numpy(observation.objects).to(device)[None, None, :, :]
        output, hidden = policy.state(ctx, previous, response, hidden, lexical)
        record["forward_passes"] += 1
        if lexical:
            token = int(policy.assembly(output)[0, 0].argmax().item())
            record["lexical_tokens"].append(token)
            if token == STOP:
                record["completed"] = not line
                if line:
                    record["error"] = "partial assembly line"
                break
            previous[0, 0] = torch.tensor([token, 2, 2], device=device)
            if token != assembly.index["\n"]:
                line.append(token)
                if len(line) > WIDTH:
                    record["error"] = "assembly line exceeds 3 fields"
                    break
                continue
            try:
                record["parser_calls"] += 1
                packet = assembly.parse(line)
            except (ValueError, IndexError):
                record["error"] = "unparseable assembly"
                break
            line = []
        else:
            logits = policy.heads(output, bank)
            ids = torch.stack([head[0,0].argmax() for head in logits]).tolist()
            try:
                packet = decode_packet(ids)
            except ValueError:
                record["error"] = "invalid numeric packet"
                break
            if packet is None:
                record["completed"] = True
                break
            record["native_packets"] += 1
        if len(record["packets"]) >= MAX_PACKETS:
            record["error"] = "packet budget exhausted"
            break
        applied = packet
        if packet[:2] == (4, 7) and len(packet) == 3:
            if selected < len(oracle_calls):
                applied = (4, 7, int(oracle_calls[selected]))
                record["interventions"].append(dict(kind="oracle_handle", at=len(record["packets"]),
                                                    generated=list(packet), executed=list(applied)))
            selected += 1
        if fault and packet[0] == 6 and len(packet) == 3:
            applied = (*packet[:2], packet[2] + 1)
            record["interventions"].append(dict(kind="stale_revision", at=len(record["packets"]),
                                                generated=list(packet), executed=list(applied)))
            fault = False
        # Native generation crosses the ABI boundary as integers, including
        # malformed packets; the device owns all permissions and type checks.
        reply = session.step(applied)
        record["packets"].append(list(applied))
        record["receipts"].append(list(reply))
        observation.update(applied, reply, feedback)
        if not lexical:
            previous[0,0] = torch.tensor(encode_packet(applied), device=device)
    if not record["completed"] and "error" not in record:
        record["error"] = "generation budget exhausted"
    synchronize(device)
    record["seconds"] = time.perf_counter() - start
    record["neural_context_encodings"] = 1
    record["final_image_sha256"] = hashlib.sha256(session.dump()).hexdigest()
    return record


def learned_library(policy, config):
    from . import corpus
    from .storage import Storage
    library, checks = {}, []
    for _, prompt, expected in corpus.memory_lessons():
        expected = list(map(tuple, expected))
        reference = Storage([])
        for action in expected:
            if reference.step(action)[0] != 0:
                raise ValueError("invalid helper reference")
        observed = Storage([])
        record = generate(policy, prompt, observed, lexical=config["arm"] == "assembly",
                          feedback=config["feedback"])
        # Accept the bank only if the generated state equals the complete clean
        # reference. Extra read-only probes do not alter the exported object.
        match = record["completed"] and observed.dump() == reference.dump()
        slot = next(p[1] for p in reversed(expected) if p[0] == 6)
        if match:
            library[slot] = [tuple(p) for p in record["packets"]]
        checks.append(dict(prompt=prompt, slot=slot, accepted=match, **record))
    return library, checks


def result(case, session, record, previous=None):
    from . import corpus
    if previous is None:
        score = corpus.verify(case, session)
    else:
        score = corpus.verify(case, session, previous=previous)
    return dict(case=case.key, prompt=case.prompt, cohort=case.cohort,
                law=case.law, layout_seed=case.seed, execution=score, generation=record)


def panel(policy, config, cases, condition, library):
    from . import corpus
    memory = config["memory"]
    use_oracle_objects = condition == "reference_library"
    feedback = config["feedback"] and condition not in ("no_feedback", "fault_no_feedback")
    trials = []
    for case in cases:
        env = corpus.build(case, memory=memory, learned_library=None if use_oracle_objects else library)
        calls = ()
        if condition == "oracle_selection":
            calls = [p[2] for p in corpus.teacher(case, memory=True) if tuple(p[:2]) == (4,7)]
        record = generate(policy, case.prompt, env, lexical=config["arm"] == "assembly",
                          feedback=feedback, oracle_calls=calls,
                          fault=condition in ("fault_feedback", "fault_no_feedback"))
        item = result(case, env, record)
        if memory:
            # Compare CALL operands after generation for selection accuracy.
            gold = [p[2] for p in corpus.teacher(case, memory=True) if tuple(p[:2]) == (4,7)]
            actual = [p[2] for p in record["packets"] if tuple(p[:2]) == (4,7) and len(p)==3]
            item["selection"] = dict(expected=gold, actual=actual, exact=gold == actual)
        trials.append(item)
    return trials


def live_demo(policy, config, library):
    from . import corpus
    from .storage import Storage
    a, b = corpus.demo_pair()
    session = corpus.build(a, memory=config["memory"], learned_library=library)
    first = result(a, session, generate(policy, a.prompt, session, config["arm"] == "assembly",
                                        config["feedback"]))
    arrivals = corpus.layout(a)[1]
    before_events = []
    for i, entry in enumerate(arrivals[:2], 1):
        status = session.arrive(entry)
        before_events.append(dict(status=list(status), state=corpus.audit_state(a, session, i)))
    initial_files = {node["id"]: hashlib.sha256(node["content"]).hexdigest()
                     for node in session.snapshot() if node["kind"] == "file"}
    # This is the same persisted store. The second model call receives only its
    # natural-language preference and the ordinary device responses.
    session = Storage.load(session.dump())
    updated = generate(policy, b.prompt, session, config["arm"] == "assembly", config["feedback"])
    second = dict(case=b.key, prompt=b.prompt, generation=updated,
                  execution=corpus.verify(b, session, previous=a, previous_arrivals=2))
    final = {node["id"]: hashlib.sha256(node["content"]).hexdigest()
             for node in session.snapshot() if node["kind"] == "file"}
    after_events = []
    for i, entry in enumerate(arrivals[2:], 3):
        status = session.arrive(entry)
        after_events.append(dict(status=list(status), state=corpus.audit_state(
            b, session, i, previous=a, previous_arrivals=2)))
    # Deliberately submit an invalid candidate after the learned replacement.
    # The receipt and before/after byte digests make rollback independently checkable.
    before = hashlib.sha256(session.dump()).hexdigest()
    invalid = [(3,1,0), (4,5), (6,16,2)]
    refusals = [list(session.step(p)) for p in invalid]
    after = hashlib.sha256(session.dump()).hexdigest()
    return dict(first=first, second=second, preserved=initial_files == final,
                first_arrivals=before_events, second_arrivals=after_events,
                invalid_candidate=dict(packets=invalid, receipts=refusals,
                                       before=before, after=after, rejected=refusals[-1][0]!=0 and before==after))
