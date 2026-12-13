"""Check the frozen C parameters and historical exclusions without training."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import struct

from .runtime import EXP, HERE, SEEDS

SHAPES = {"guide_w1": [6, 24, 122], "guide_b1": [6, 24],
          "guide_w2": [6, 24], "guide_b2": [6]}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify(evidence, header):
    expected = json.loads((evidence / "training.json").read_text())
    c_source = header.read_bytes()
    blob = (evidence / "policy.safetensors").read_bytes()
    check(sha256(c_source).hexdigest() == expected["weights_sha256"], "header checksum")
    check(sha256(blob).hexdigest() == expected["safetensors_sha256"], "checkpoint checksum")
    check(expected["seeds"] == list(SEEDS), "unexpected seed order")
    size, = struct.unpack_from("<Q", blob)
    description = json.loads(blob[8:8+size])
    payload = blob[8+size:]
    check(description.keys() == SHAPES.keys(), "unexpected checkpoint tensors")
    check(len(payload) == 6 * 2977 * 4, "unexpected payload size")
    for name, shape in SHAPES.items():
        desc = description[name]
        check(desc["shape"] == shape and desc["dtype"] == "F32", name + " type or shape")
        start, stop = desc["data_offsets"]
        declaration = "static const float " + name + "".join(f"[{n}]" for n in shape) + "="
        _, marker, tail = c_source.decode("ascii").partition(declaration)
        check(bool(marker) and declaration not in tail, name + " declaration")
        encoded = tail.split(";", 1)[0]
        values = [float.fromhex(n) for n in re.findall(r"(-?0x[0-9a-f.]+p[+-]?\d+)f", encoded)]
        check(0 <= start < stop <= len(payload) and
              struct.pack(f"<{len(values)}f", *values) == payload[start:stop], name + " values")
    fresh = (HERE / "blocked-rows.json").read_bytes()
    check(sha256(fresh).hexdigest() == expected["blocked_v14_sha256"], "exclusion checksum")
    prior = EXP / "native_modality_v13/guidance/blocked-rows.json"
    excluded = set(json.loads(fresh)) | set(json.loads(prior.read_text()))
    retained = json.loads((evidence / "row-digests.json").read_text())
    for split in ("train", "dev"):
        for kind in ("target", "graph"):
            rows = retained[split + "_" + kind]
            check(rows and not excluded.intersection(rows), "missing or overlapping " + split + " " + kind)
    print("Verified 17,862 float32 values and both historical digest partitions.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--header", type=Path, default=HERE / "weights.h")
    args = parser.parse_args()
    verify(args.evidence, args.header)
