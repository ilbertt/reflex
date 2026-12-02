"""Imports shared by the independent workbench scripts."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
V3 = HERE.parent
EXPERIMENTS = V3.parent
V1 = EXPERIMENTS / "native_modality_v1"
V2 = EXPERIMENTS / "native_modality_v2"
ABI = EXPERIMENTS / "native_computational_abi"
sys.path[:0] = [str(V3), str(EXPERIMENTS), str(V2), str(V1), str(ABI)]
