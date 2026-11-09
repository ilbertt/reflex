from __future__ import annotations

import numpy as np
import torch

from crd.backbone import RepCache
from crd.model import ConditionedController, distillation_loss
from crd.tasks import task_prompt, teacher_record
from crd.text_baseline import assemble
from ncm.model import sequence_loss
from ncm.observations import action_target, ncm_trace, task_arrays
from ncm.programs import make_scenario
from ncm.vm import Machine


def _inputs(condition):
    scenario = make_scenario(("add3",), "train", 0)
    trace = ncm_trace(scenario)
    values = torch.from_numpy(trace["values"][None])
    feedback = torch.from_numpy(trace["feedback"][None])
    targets = torch.from_numpy(trace["targets"][None])
    mask = torch.ones(1, values.shape[1], dtype=torch.bool)
    arrays = task_arrays(scenario, False)
    task = {k: torch.from_numpy(v[None]) for k, v in arrays.items()}
    reps = None
    if condition != "scratch":
        length = 5
        reps = {"hidden": torch.randn(1, length, 896),
                "pooled": torch.randn(1, 896),
                "mask": torch.ones(1, length, dtype=torch.bool)}
    return scenario, values, feedback, task, targets, mask, reps


def test_all_conditions_forward_structured_loss():
    for condition in ("scratch", "static", "token", "latent", "latent_distill",
                      "static_random", "static_shuffled", "token_shuffled"):
        scenario, values, feedback, task, targets, mask, reps = _inputs(condition)
        model = ConditionedController(condition, hidden=32, recurrent=32, plans=4)
        outputs = model.forward_sequence(values, feedback, task, reps)
        loss = sequence_loss(outputs, targets, mask, model.kind)
        assert torch.isfinite(loss)
        if condition.startswith("latent"):
            assert outputs["plan"].shape == (1, 4, 32)
        else:
            assert outputs["plan"] is None


def test_latent_distillation_has_paired_gradient_and_inference_is_task_only():
    scenario, values, feedback, task, targets, mask, reps = _inputs("latent_distill")
    model = ConditionedController("latent_distill", hidden=32, recurrent=32, plans=4)
    outputs = model.forward_sequence(values, feedback, task, reps)
    length = len(scenario.program)
    programs = torch.from_numpy(np.stack([action_target(a) for a in scenario.program]))[None]
    program_mask = torch.ones(1, length, dtype=torch.bool)
    loss, stats = distillation_loss(model, outputs["plan"], programs, program_mask)
    loss.backward()
    assert torch.isfinite(loss)
    assert model.program_encoder.op.weight.grad is not None
    # The privileged modules are not on the task-only inference path.
    model.program_encoder = None
    model.distill_projection = None
    model.eval()
    with torch.no_grad():
        outputs = model.forward_sequence(values, feedback, task, reps)
    assert outputs["plan"].shape == (1, 4, 32)


def test_cache_shuffle_and_random_controls(tmp_path):
    ids = ["a", "b", "c"]
    hidden = [torch.full((2, 896), float(i)) for i in range(3)]
    payload = {"scenario_ids": ids, "hidden_size": 896, "hidden": hidden,
               "pooled": torch.arange(3 * 896).reshape(3, 896).half(),
               "random_pooled": torch.ones(3, 896), "token_counts": [2, 2, 2]}
    path = tmp_path / "cache.pt"; torch.save(payload, path)
    cache = RepCache(path)
    a = cache.one("a", "static")
    shuffled_a = cache.one("a", "static_shuffled")
    shuffled_again = cache.one("a", "static_shuffled")
    assert not torch.equal(a["pooled"], shuffled_a["pooled"])
    assert torch.equal(shuffled_a["pooled"], shuffled_again["pooled"])
    assert torch.equal(cache.one("b", "static_random")["pooled"],
                       payload["random_pooled"][1])


def test_natural_language_is_not_a_reference_program():
    scenario = make_scenario(("conditional", "popcount"), "train", 2)
    prompt = task_prompt(scenario)
    assert "CONST v" not in prompt and "BRANCH v" not in prompt
    assert task_prompt(scenario, True) != prompt
    record = teacher_record(scenario)
    assert len(record["actions"]) == scenario.reference_steps
    assert len(record["intermediate_states"]) == scenario.reference_steps
    assert record["final_outcome"]["success"]


def test_text_baseline_assembler_executes_same_vm_and_rejects_partial_program():
    program = assemble("CONST v0, 2\nCONST v1, 3\nADD v2, v0, v1\nHALT")
    machine = Machine(); machine.run(program)
    assert machine.halted and machine.regs[2] == 5
    loop = assemble("CONST v0, 2\nLABEL loop\nCONST v1, 1\nSUB v0, v0, v1\nBRANCH v0, loop\nHALT")
    machine = Machine(); machine.run(loop)
    assert machine.regs[0] == 0 and machine.steps == 8
    try:
        assemble("CONST v0, 1")
        assert False, "missing HALT should fail"
    except ValueError:
        pass
