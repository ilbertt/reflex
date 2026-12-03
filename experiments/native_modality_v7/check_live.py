"""Verify fresh execution; wall-clock measurements may vary across machines."""
import json
import sys
from pathlib import Path

root=Path(sys.argv[1])
for wording in ("canonical","independent"):
    record=json.loads((root/f"demo-{wording}/demo-summary.json").read_text())
    assert record["initial_valid"] and record["revision_valid"] and record["unchanged_work"]
    assert record["output_count"]==record["jobs"]==12 and record["routine_inference_count"]==0
    assert len(record["generation"])==2 and all(r["numeric"] and r["forward_passes"]==1 for r in record["generation"])
    if wording=="canonical":
        assert record["decisions_correct"]==record["decisions"] and record["pending_at_revision"]>0
        assert record["done_at_revision"]>0
stress=json.loads((root/"probe/probe-summary.json").read_text())
assert stress["maximum_verified"] and stress["old_timer_rejected"] and stress["retained_snapshot"]
print("Verified fresh worker policy installation, revision and deadline behavior.")
