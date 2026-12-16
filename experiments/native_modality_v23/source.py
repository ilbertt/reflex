"""Offline v23 comparison results have numerical 0/1 return values."""
import ast
from unittest.mock import patch
from ..native_modality_v20 import text_judge as old


class NumericReturn(old.Diagnostic):
    def expr(self,n):
        value=super().expr(n)
        if isinstance(n,ast.Tuple) and len(value)==2 and type(value[0]) is bool:
            return int(value[0]),value[1]
        return value


def run(*args):
    with patch.object(old,'Diagnostic',NumericReturn):
        return old.run(*args)


def check(*args):
    with patch.object(old,'Diagnostic',NumericReturn):
        return old.check(*args)
