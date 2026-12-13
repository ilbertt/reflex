"""Compile and call the guest's exact numerical encoder and ranker on Linux."""
import ctypes as C
import os
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1]
SEEDS = (13, 37, 73)
GUIDES = ("legacy", "operands")
I, F = C.c_int, C.c_float
CC = [os.environ.get("CC", "clang"), "-std=c11", "-O2", "-ffp-contract=off",
      "-I", EXP / "native_modality_v10/machine", "-I", EXP / "native_modality_v11",
      "-I", EXP / "native_modality_v12/discovery"]


def test_encoder(directory):
    exe = directory / "operands_test"
    subprocess.run([*CC, "-Wall", "-Wextra", "-Werror", HERE / "operands.c",
                    HERE / "operands_test.c", "-o", exe], check=True)
    subprocess.run([exe], check=True)


def inputs(prompt, graph, origin=None, feedback=(), control=0):
    if not 0 < len(graph) <= 16 or len(feedback) > 3:
        raise ValueError("outside the guest ABI")
    program = (I * 65)(len(graph), *(x for row in graph for x in row))
    family = (I * 7)(*origin) if origin else None
    labels = (I * 24)(*(x for row in feedback for x in row))
    return prompt.encode(), program, family, labels, len(feedback), control


class Policy:
    def __init__(self, directory, *, original=False, weights=None):
        output = directory / ("original.so" if original else "scores.so" if weights else "features.so")
        if original:
            sources = ["-DREFLEX13_FEATURES_ONLY", EXP / "native_modality_v13/guidance/policy.c"]
        else:
            flag = ('-DREFLEX14_WEIGHTS="' + str(weights.resolve()) + '"'
                    if weights else "-DREFLEX14_FEATURES_ONLY")
            sources = [flag, HERE / "policy.c", HERE / "operands.c"]
        subprocess.run([*CC, "-shared", "-fPIC", *sources, "-o", output], check=True)
        self.lib = C.CDLL(str(output))
        args = [C.c_char_p, C.POINTER(I), C.POINTER(I), C.POINTER(I), I, I]
        self.lib.v13_features.argtypes = [*args, C.POINTER(F)]
        self.lib.v13_features.restype = None
        if not original:
            self.lib.v14_guide.argtypes = self.lib.v14_seed.argtypes = [I]
            if self.lib.v14_guide(-1) or self.lib.v14_guide(2) or self.lib.v14_seed(3):
                raise ValueError("invalid policy selector accepted")
        if weights:
            self.score = self.lib.v13_score
            self.score.argtypes = args
            self.score.restype = F

    def select(self, guide, index):
        if not self.lib.v14_guide(guide) or not self.lib.v14_seed(index):
            raise ValueError((guide, index))

    def features(self, arguments):
        result = (F * 122)()
        self.lib.v13_features(*arguments, result)
        return bytes(result)
