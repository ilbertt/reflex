import numpy as np
import pytest
import torch

from nde.dataflow import (DFAction, DataflowFault, DataflowMachine, MAX_VALUES,
                          OP_INDEX, compile_ncm)
from nde.model import DataflowController, constant_value
from nde.lower import differential, lower_program, select_program, trace_to_program
from nde.chunks import forward_chunk_sequence, speculate
from nde.observations import batch, prepare
from nde.model import sequence_loss
from nde.observations import observation, one_step, task_tensors
from nde.tasks import load_split
from ncm.vm import MEM_BASE

DATA = "experiments/neural_dataflow_execution/results/data"


def machine():
    return DataflowMachine(list(range(16)), [0] * 64)


def test_automatic_identity_provenance_and_immutable_values():
    m = machine()
    created = m.step(DFAction("ADD", 1, 2))
    assert created == 16 and m.values[1].content == 1
    assert m.values[created].dependencies == (1, 2)
    assert m.values[created].creation_op == "ADD"
    assert m.content(created) == 3 and m.content(1) == 1
    second = m.step(DFAction("ADD", created, 0))
    assert second != created and m.content(second) == 3
    assert m.content(created) == 3 and m.uses[created] == 1


def test_exact_arithmetic_and_validation():
    m = DataflowMachine([0xFFFFFFFF] + [0] * 15, [0] * 64)
    one = m.step(DFAction("CONST", imm=1))
    add = m.step(DFAction("ADD", 0, one))
    assert m.content(add) == 0
    with pytest.raises(DataflowFault): m.step(DFAction("ADD", 999, one))
    with pytest.raises(DataflowFault): m.step(DFAction("CONST", imm=2048))
    with pytest.raises(DataflowFault): m.step(DFAction("LOAD", one))


def test_little_endian_memory_side_effects_and_aliasing():
    initial = [0x11223344] + [0] * 63
    m = DataflowMachine([MEM_BASE] + [0] * 15, initial)
    value = m.step(DFAction("LOAD", 0))
    assert m.content(value) == 0x11223344
    changed = m.step(DFAction("CONST", imm=0x7EF))
    m.step(DFAction("STORE", 0, changed))
    assert m.memory_words()[0] == 0x7EF
    assert m.content(value) == 0x11223344  # LOAD result does not alias memory
    reloaded = m.step(DFAction("LOAD", 0))
    assert reloaded != value and m.content(reloaded) == 0x7EF
    with pytest.raises(DataflowFault): m.step(DFAction("STORE", 1, changed))


def test_return_halt_and_bounded_execution():
    m = machine()
    m.step(DFAction("RETURN", 3)); m.step(DFAction("HALT"))
    assert m.halted and m.outputs == [3]
    with pytest.raises(DataflowFault): m.step(DFAction("CONST", imm=0))


def test_all_reference_programs_verify_with_phi_loops():
    for split in ("val", "test", "ood"):
        for scenario in load_split(DATA, split):
            result = scenario.program.run(scenario.initial_machine())
            assert scenario.verify(result), scenario.scenario_id
    assert any(i.op == "PHI" for s in load_split(DATA, "test") for i in s.program.instructions)


def test_actual_value_handle_relabeling_preserves_dataflow_semantics():
    m = machine(); first = m.step(DFAction("ADD", 2, 3))
    mapping = {old: len(m.values) - 1 - old for old in m.values}
    relabeled = m.relabelled(mapping)
    new_first = mapping[first]
    assert relabeled.content(new_first) == 5
    assert relabeled.values[new_first].dependencies == (mapping[2], mapping[3])
    second = relabeled.step(DFAction("ADD", new_first, mapping[4]))
    assert relabeled.content(second) == 9


def test_value_observation_permutation_preserves_contents_and_dependencies():
    m = machine(); value = m.step(DFAction("ADD", 2, 3))
    p = np.random.default_rng(9).permutation(len(m.values)).tolist()
    obs = observation(m, p)
    index = obs["handles"].tolist().index(value)
    assert obs["contents"][index] == 5
    assert obs["dependency_contents"][index].tolist() == [2, 3]


def test_compositional_constants_cover_exact_signed_12_bit_domain():
    from ncm.vm import signed
    for raw in range(4096):
        logits = torch.full((3, 16), -10.0)
        for digit in range(3): logits[digit, (raw >> (4 * digit)) & 15] = 10.0
        assert constant_value(logits, "compositional") == signed(raw, 12)


def test_unrolled_generated_trace_lowering():
    m = machine()
    actions = [DFAction("CONST", imm=2), DFAction("ADD", 16, 1),
               DFAction("BRANCH", 16, imm=1), DFAction("PHI", 17),
               DFAction("RETURN", 18), DFAction("HALT")]
    for action in actions: m.step(action)
    program = trace_to_program(actions, machine())
    result = program.run(machine())
    assert result.outputs == [3]
    assert differential(program, machine())


def test_action_chunk_placeholders_and_exact_commit():
    m = machine()
    first = DFAction("CONST", imm=5)
    hypothetical = speculate(m, first)
    assert hypothetical.content(16) == 0 and hypothetical.values[16].creation_op == "CONST"
    second = DFAction("ADD", 16, 0)
    hypothetical2 = speculate(hypothetical, second)
    assert hypothetical2.values[17].dependencies == (16, 0)
    # Speculation never changes the actual machine; committed actions are exact.
    assert len(m.values) == 16
    m.step(first); m.step(second)
    assert m.content(17) == 5


def test_bitwise_constant_decoder_shapes_and_loss():
    item = prepare(load_split(DATA, "val")[:1], "df_pointer")
    packed = batch(item, [0])
    from ncm.observations import task_arrays
    task = {name: torch.from_numpy(value[None]) for name, value in
            task_arrays(item[0].scenario.base, False).items()}
    model = DataflowController("df_pointer", immediate="bitwise")
    outputs = model.forward_sequence(packed, task)
    assert outputs["const"].shape == packed["targets"][..., 4].shape + (12,)
    loss = sequence_loss(outputs, packed, model.kind, model.immediate)
    loss.backward()
    assert torch.isfinite(loss)


def test_chunk_training_masks_unknown_values_and_backpropagates():
    item = prepare(load_split(DATA, "val")[:2], "df_pointer")
    packed = batch(item, [0, 1])
    model = DataflowController("df_pointer")
    from ncm.observations import task_arrays
    task = {name: torch.from_numpy(np.stack([task_arrays(x.scenario.base, False)[name]
                                             for x in item]))
            for name in task_arrays(item[0].scenario.base, False)}
    outputs = forward_chunk_sequence(model, packed, task, 4)
    loss = sequence_loss(outputs, packed, model.kind, model.immediate)
    loss.backward()
    assert torch.isfinite(loss)


def test_rv32i_lowering_loops_memory_and_random_temporaries():
    assert differential(select_program(), machine())
    scenarios = load_split(DATA, "test")[:18]
    scenarios += [s for s in load_split(DATA, "ood") if s.ood_group == "composition"][:9]
    for scenario in scenarios:
        assert differential(scenario.program, scenario.initial_machine(), (9, 4, 17))


def test_pointer_attention_is_permutation_equivariant():
    scenario = load_split(DATA, "val")[0]
    m = scenario.initial_machine()
    scenario.program.run(m) if False else None
    base = observation(m)
    p = np.random.default_rng(4).permutation(len(m.values)).tolist()
    permuted = observation(m, p)
    model = DataflowController("df_pointer").eval()
    task = model.encode_task(task_tensors(scenario))
    with torch.no_grad():
        h0 = model.initial_state(1)
        h1, a = model.step(one_step(base), task, h0)
        h2, b = model.step(one_step(permuted), task, h0)
    torch.testing.assert_close(a["op"], b["op"], atol=1e-5, rtol=1e-5)
    order = torch.tensor(p)
    for name in ("src1", "src2", "src3"):
        torch.testing.assert_close(b[name], a[name][:, order], atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(h1, h2, atol=2e-5, rtol=2e-5)
