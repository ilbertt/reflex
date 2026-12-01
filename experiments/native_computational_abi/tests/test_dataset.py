"""Regression tests for family leakage and mislabeled supervision."""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("build_dataset", ROOT / "dataset/build.py")
dataset = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dataset)


class DatasetTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.encoder = Path(os.environ.get("REFLEX_ENCODER", ROOT / "target/release/reflex-encode"))

    def copy_case(self, name, ident=None, **changes):
        path = self.root / "artifacts" / (ident or name)
        shutil.copytree(ROOT / "artifacts" / name, path)
        v = dataset.read_json(path / "verification.json")
        v.update(changes)
        v["id"] = path.name
        dataset.store(path / "verification.json", v)
        return path

    def test_duplicates_stay_together_and_negative_rows_stay_labeled(self):
        for name in ("arkanoid", "snake", "falling_sand", "mandelbrot"):
            self.copy_case(name)
        self.copy_case("snake", "copy", family="unrelated", origin="model", functional_pass=False)
        self.copy_case("falling_sand", "unknown", origin="model", functional_pass=None)
        pending = self.root / "results/generations/pending.json"
        pending.parent.mkdir(parents=True)
        dataset.store(pending, {"id": "pending"})
        rows, stats = dataset.build(self.root, self.encoder)
        rows = {r["id"]: r for r in rows}
        self.assertEqual(rows["snake"]["split"], rows["copy"]["split"])
        self.assertEqual(rows["falling_sand"]["split"], rows["unknown"]["split"])
        self.assertFalse(rows["copy"]["verified_supervision"])
        self.assertFalse(rows["unknown"]["verified_supervision"])
        self.assertEqual(stats["total_attempts"], 7)
        self.assertEqual(stats["paired"], 6)
        self.assertEqual(stats["distinct_canonical_streams"], 4)
        self.assertEqual(stats["groups"], 4)

    def test_tampered_executable_fails_reencoding(self):
        path = self.copy_case("snake")
        (path / "program.bin").write_bytes(b"broken")
        with self.assertRaisesRegex(ValueError, "saved native image differs"):
            dataset.build(self.root, self.encoder)


if __name__ == "__main__":
    unittest.main()
