"""Rebuild the archived aggregates without writing to the published result files."""
from pathlib import Path
import subprocess
import sys
import tempfile

EXP = Path(__file__).resolve().parents[1]
REL = Path("experiments/neural_dataflow_execution")

def main():
    with tempfile.TemporaryDirectory() as temp:
        dest = Path(temp) / REL
        results = dest / "results"
        results.mkdir(parents=True)
        for src in (EXP / "results").glob("*.json"):
            if src.name not in ("metrics.json", "oracle_summary.json"):
                (results / src.name).symlink_to(src)
        (results / "data").symlink_to(EXP / "results/data", target_is_directory=True)
        (dest / "checkpoints").symlink_to(EXP / "checkpoints", target_is_directory=True)
        subprocess.run([sys.executable, "-m", "nde.summarize", "--root", str(REL)], cwd=temp, check=True)
        for name in ("metrics.json", "oracle_summary.json"):
            expected = subprocess.check_output(["git", "show", f"HEAD:{REL}/results/{name}"], cwd=EXP)
            if (results / name).read_bytes() != expected:
                raise ValueError(f"{name} differs from the checked-out Git revision")
    print("Rebuilt recorded dataflow metrics and oracle summary.")

if __name__ == "__main__":
    main()
