"""Verify independent Boat runs against released v17 evidence. No model fitting here."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

from experiments.native_modality_v15.replay import canonical, compare
from experiments.native_modality_v16.study.receipt import (
    no_time, require, sha, valid_hash, verify_crash, verify_demo,
    verify_legacy, verify_schedule,
)
from .corpus.build import audit
from .evaluate import summarize
from .guest.demo import FIXTURE, PROMPTS


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    obj = json.loads(path.read_bytes())
    require(bool(obj), f"empty evidence: {path.name}")
    canonical(obj)  # Reject nonfinite measurements.
    return obj


def legacy(root):
    def load(name):
        return read(root / (name + ".json"))

    checks = {}
    for name in ("fixture", "protection"):
        report = load(name)
        require(report["fixture"] is (name == "fixture"), name)
        require(report["checks"] and all(row["passed"] is True and row["name"]
                                         for row in report["checks"]), name)
        checks[name] = report["checks"]
    context = load("context")
    require(context["passed"] == len(context["checks"]) > 0, "context checks")
    firmware = load("firmware")
    require(firmware["reports"] == [1445, 700] and firmware["new_generation"] == 4,
            "OVMF recovery")
    return dict(checks=checks, context=context, firmware=no_time(firmware),
                safety=load("safety"), v15=verify_legacy(root, load),
                crash=verify_crash(load("crash/crash")),
                schedule=verify_schedule(load("schedule/schedule")),
                demo=verify_demo(root, load("demo/demo")))


def models(root, pairs_hash):
    # Compare sampled inputs exactly. No adapters are needed to rescore these.
    files = {}
    for pattern in ("*/predictions.json", "*/metrics.json", "*/fit.json",
                    "*-means.npy", "*-means.json"):
        for path in sorted(root.glob(pattern)):
            files[path.relative_to(root).as_posix()] = digest(path)
            if path.name == "metrics.json":
                metrics = read(path)
                if "pairs_sha256" in metrics:
                    require(metrics["pairs_sha256"] == pairs_hash, "training corpus hash")
                for key in ("lm_head_calls", "text_decodes", "generate_calls"):
                    if key in metrics and metrics.get("arm") not in ("text","unadapted"):
                        require(metrics[key] == 0, f"unexpected native text path {key}")
    require(any(k.endswith("/predictions.json") and "pilot" not in k and
                not k.startswith("guest/") for k in files), "missing model predictions")
    return files


def scores(root, pairs):
    summary = read(root / "scores.json")
    details = read(root / "details.json")
    require(summary.keys() == details.keys() and "retrieval" in details, "arm set")
    expected = [(p["id"], p["split"], p["family"]) for p in pairs if p["split"] != "train"]
    for arm, records in details.items():
        compare(arm + " requests", expected,
                [(p["id"], p["split"], p["family"]) for p in records])
        groups = {}
        for split in ("test", "dev", "wording"):
            group = [r for r in records if r["split"] == split]
            require(bool(group), "missing split")
            groups[split] = summarize(group)
            for record in group:
                for choice in record["choices"].values():
                    require(0 <= choice["answers"] <= 3 and
                            0 <= choice["checks"] <= 4 * choice["answers"], "probe cap")
                    require((choice["index"] is None) == (choice["status"] == "abstain"),
                            "selection status")
        compare(arm + " recomputation", groups, summary[arm])
    return dict(summary=summary, details=details)


def guest(root, pairs):
    check = read(root / "guest/guest-check.json")
    records = read(root / "guest/guest-details.json")
    require(valid_hash(check["model_sha256"]), "export digest")
    for candidate in (root / "models/guest/guest.bin", root / "guest/guest.bin"):
        if candidate.exists():
            require(digest(candidate) == check["model_sha256"], "student bytes")
    counts = {}
    by_prompt = {}
    for row, pair in zip(records, pairs, strict=True):
        require(row["id"] == pair["id"], "student example order")
        n = len(pair["cases"]) - 3
        require(n > 0 and 0 <= row["passed"] <= n, "guest case count")
        require(row["correct"] == (row["valid"] and row["passed"] == n), "guest verdict")
        require(row["exact"] == (row["rc"] == 0 and row["rows"] == pair["rows"]), "guest exact")
        c = counts.setdefault(pair["split"], Counter())
        c.update(requests=1, stopped=int(row["rc"] == 0), calls=row["passes"],
                 hidden_trials=n if row["valid"] else 0)
        for key in ("parity", "valid", "exact", "correct"):
            c[key] += int(row[key])
        by_prompt[pair["prompt"]] = row
    compare("guest C aggregate", counts, check["split"])
    return dict(report=check, details=records), by_prompt


def live(root, by_prompt):
    report = read(root / "guest-demo.json")
    require(set(report) == set(PROMPTS), "guest dialogues")
    for name, dialogue in report.items():
        require(len(dialogue["boot_ms"]) == 2 and len(dialogue["write_ms"]) == 3,
                "cold storage cycle")
        require(dialogue["rollback"] and dialogue["restored_forwards"] == 0,
                "rollback or post-boot inference")
        require(dialogue.pop("frame_count") > 0 and dialogue["frames"], "frame capture")
        disk = root / name / "disk.raw"
        require(valid_hash(dialogue["disk_sha256"]), "workspace hash")
        if disk.exists():
            require(disk.stat().st_size == 4 * 1024 * 1024 and
                    digest(disk) == dialogue["disk_sha256"], "workspace bytes")
        require(len(dialogue["attempts"]) == 2, "utility count")
        for i, attempt in enumerate(dialogue["attempts"]):
            prompt = PROMPTS[name][i]
            require(attempt["prompt"] == prompt, "guest request")
            # Verify actual guest numerical emissions against the independent C decoder.
            decoded = by_prompt[prompt]
            compare(name + " C rows", decoded["rows"], attempt["emitted"])
            require(decoded["passes"] == attempt["passes"] and
                    decoded["rc"] == attempt["decoder_status"], "guest decoder")
            admitted = attempt["admission_status"] == 0
            require(admitted == attempt["admitted"] and (not admitted or decoded["valid"]),
                    "guest admission")
            want = FIXTURE["steps"][i]["initial" if not i else "after_append"]
            job = attempt["actual"]
            require(attempt["expected"] == want and attempt["correct"] ==
                    (admitted and job[6] == want and job[5] == job[7] == 0), "utility verdict")
        compare(name + " recovered state", dialogue["attempts"][1]["actual"], dialogue["restored"])
        before, after = dialogue["append"], dialogue["post_boot"]
        success = (all(a["correct"] for a in dialogue["attempts"]) and
                   before[6] == FIXTURE["steps"][0]["after_append"] and
                   after[6] == FIXTURE["steps"][1]["after_restart"] and
                   before[5] == before[7] == after[5] == after[7] == 0)
        require(dialogue["workflow_correct"] == success, "workflow verdict")
    return no_time(report)


def collect(root):
    images = read(root / "images.json")
    require(valid_hash(images["base_sha256"]) and valid_hash(images["archive_sha256"]),
            "image metadata")
    for name in ("reflex-v17.elf", "reflex-v17-uefi.img"):
        entry = images["images"][name]
        require(valid_hash(entry["sha256"]) and entry["bytes"] >= entry["shared_bytes"] > 0, name)
        if (root / name).exists():
            require(digest(root / name) == entry["sha256"], name)
    records = read(root / "data/pairs.json")
    info = read(root / "data/audit.json")
    require(info["pairs_sha256"] == digest(root / "data/pairs.json"), "paired input digest")
    require(info["checks"] == sum(len(r["cases"]) for r in records) and
            info["requests"] == len(records), "paired input coverage")
    compare("split audit", audit(records), info["panels"])
    prior = read(root / "prior.json")
    require(prior["teacher_text_pass"] == 15 and prior["reachable"] == 10 and
            prior["v16_native_top8_pass"] == 0, "historical intervention")
    decoded, by_prompt = guest(root, records)
    illustration=read(root/"illustration/illustration.json")
    illustration.pop("frame_count")
    illustration.pop("boots")
    require(illustration["disk_sha256"]==digest(root/"illustration/disk.raw"),"illustration disk")
    return dict(images=images, corpus=info, prior=prior, models=models(root / "models",info["pairs_sha256"]),
                illustration=no_time(illustration),devices=read(root/"devices/devices.json"),
                repair=read(root/"repair/repair.json"),stress=read(root/"stress.json"),
                guest_safety=read(root/"live/guest-safety.json"),
                scores=scores(root / "scores",records), guest=decoded, live=live(root / "live",by_prompt),
                legacy=legacy(root / "legacy"))


def check(old, new):
    require(not old.samefile(new), "separate archives required")
    a,b = collect(old),collect(new)
    for name in a:
        compare(name, a[name], b[name])
    commit = subprocess.check_output(["git","rev-parse","HEAD"], cwd=Path(__file__).parent,
                                     text=True).strip()
    require(bool(re.fullmatch("[0-9a-f]{40}",commit)), "Git revision")
    prev = b["legacy"]
    return dict(matched=True, comparison_checkout=commit, build_metadata=b["images"],
                regenerated_pretrained_outputs=False, retrained_student=False,
                archived_source="RunPod predictions and features rescored on Boat",
                deterministic_sections_sha256={k:sha(canonical(v).encode()) for k,v in b.items()},
                corpus=b["corpus"], guest=b["guest"]["report"],
                post_hoc=b["illustration"]["success"],controller=b["devices"]["methods"],
                accepted_native_stress=b["stress"],safety=b["guest_safety"],
                held_out={arm:dict(n=v["test"]["n"],first=v["test"]["first"],
                                   feedback=v["test"]["feedback"])
                          for arm,v in b["scores"]["summary"].items()},
                workflows={k:dict(correct=v["workflow_correct"], restored_forwards=v["restored_forwards"],
                                  admitted=[r["admitted"] for r in v["attempts"]],
                                  workspace_sha256=v["disk_sha256"]) for k,v in b["live"].items()},
                legacy=dict(checks={k:len(v) for k,v in prev["checks"].items()},
                            context=prev["context"]["passed"],safety=len(prev["safety"]),
                            firmware=prev["firmware"],disk_boots=len(prev["crash"]["boots"]),
                            forced_terminations=prev["crash"]["forced_terminations"],
                            post_boot_results=prev["demo"]["post_boot"]["results"],
                            v15={k:v["correct"] for k,v in prev["v15"]["metrics"]["arms"].items()}),
                exclusions=["No GPU retraining or independent regeneration of archived predictions",
                            "Timings, throughput, sampled frame counts, pixels and raw logs",
                            "V16 work during timed polling and derived completion/cancellation counters",
                            "V16 integrated disk digest across runs and unflushed phase-four generation",
                            "Hardware is synthetic and is not deployed in the guest"])


if __name__=="__main__":
    if not __debug__:sys.exit("Enable assertions")
    cli=argparse.ArgumentParser()
    cli.add_argument("old",type=Path)
    cli.add_argument("new",type=Path)
    print(canonical(check(**vars(cli.parse_args()))))
