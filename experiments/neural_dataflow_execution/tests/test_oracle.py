import torch

from nde.oracle import intervene, mismatch_kind
from ncm.vm import Action, OP_INDEX


def outputs(op="ADD"):
    result = {"op": torch.zeros(1, 14), "dst": torch.zeros(1, 16),
              "src1": torch.zeros(1, 16), "src2": torch.zeros(1, 16),
              "const": torch.zeros(1, 12), "branch": torch.zeros(1, 8)}
    result["op"][0, OP_INDEX[op]] = 10
    return result


def test_all_field_oracle_is_exact_and_operation_oracle_is_bounded():
    reference = Action("ADD", 5, 2, 3)
    assert intervene(outputs("CONST"), reference, "all_fields") == reference
    operation = intervene(outputs("CONST"), reference, "operation")
    assert operation.op == reference.op and operation != reference


def test_oracle_error_categories_are_distinct():
    reference = Action("CONST", 4, imm=7)
    assert mismatch_kind(Action("CONST", 4, imm=8), reference) == "wrong_constant_value"
    assert mismatch_kind(Action("HALT"), reference) == "premature_termination"
    branch = Action("BRANCH", src1=2, imm=-3)
    assert mismatch_kind(Action("BRANCH", src1=2, imm=-2), branch) == "wrong_control_flow_target"
    assert mismatch_kind(Action("BRANCH", src1=3, imm=-3), branch) == "wrong_value_identity"
