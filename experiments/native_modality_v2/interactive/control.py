"""Model-generated single-word inspection and version-pinned state personalization."""
from contextlib import nullcontext
from unittest.mock import patch


def input_observation(engine, read_result):
    """Feed the generated READ IDs and the returned u32 as numerical input rows."""
    from modeling import BEGIN
    from native_path import wire
    field = read_result["decoded"]
    if not read_result["ok"] or read_result["applied"] or field["operation"] != "read" or field["width"] != 4:
        raise ValueError("the inspection did not return an arena word")
    words = [BEGIN, *read_result["generated_ids"], wire.IMM, *wire.integer(read_result["after"])]
    original = engine.prompt_ids
    return words, patch.object(engine, "prompt_ids",
                               lambda request:[engine.vocab + w for w in words] + original(request))


def request_word(engine, session, request, *, operation, observation=None):
    """Check the selected operation, observed word and current revision before dispatch."""
    from edit_control import PREFIX, apply_words, decode
    from kernel import Op
    if operation not in ("read","write") or not request.strip():
        raise ValueError("supply a read or write request")
    if operation == "write" and observation is None:
        raise ValueError("inspect the word before modifying it")
    record = dict(request=request, operation=operation, generated_ids=[], observation_input_ids=[],
                  ok=False, applied=False, status="refused")
    try:
        current = session.request(Op.OBSERVE)
        record["expected_version"] = current.version
        prefix = nullcontext()
        if observation is not None:
            if observation["program"] != current.program or observation["version"] != current.version:
                raise ValueError("stale inspection; inspect the current application again")
            record["observation_input_ids"], prefix = input_observation(engine, observation)
        with prefix:
            generation, = engine.generate([PREFIX + request],24,constrained=False)
        words = generation["ids"]
        record.update(generated_ids=words,stop_reason=generation["stop_reason"],
                      generation_s=generation.get("generation_s"),model_passes=generation.get("passes"))
        if generation["stop_reason"] != "commit":
            raise ValueError("model did not commit a control command")
        action = decode(words).as_dict()
        record["decoded"] = action
        if action["operation"] != operation:
            raise ValueError(f"model selected {action['operation']} during {operation} request")
        if observation is not None and action["offset"] != observation["decoded"]["offset"]:
            raise ValueError("the model selected a different word from the inspection")
        record.update(apply_words(session,words,current.version),program=current.program)
    except ValueError as exc:
        record["error"] = str(exc)
    return record
