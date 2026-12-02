#!/usr/bin/env python3
"""Reject ordinary Git blobs above 50 MiB, including ancestors of outgoing refs."""
import subprocess
import sys

LIMIT = 50 * 1024**2

def git(*args, data=None):
    return subprocess.check_output(["git", *args], input=data)

def main():
    if sys.argv[1:] == ["--index"]:
        entries = git("ls-files", "--stage", "-z").split(b"\0")
        names = {}
        for record in filter(None, entries):
            fields, path = record.split(b"\t", 1)
            mode, oid, stage = fields.split()
            if mode != b"160000" and stage == b"0":
                names[oid] = path
    elif sys.argv[1:] == ["--push"]:
        tips = [r.split()[1] for r in sys.stdin.buffer if r.strip()]
        tips = [t for t in tips if t.strip(b"0")]
        if not tips:
            return 0
        names = {}
        for line in git("rev-list", "--objects", "--stdin", data=b"\n".join(tips)+b"\n").splitlines():
            oid, _, path = line.partition(b" ")
            names[oid] = path
    else:
        raise SystemExit("use --index or --push")
    output = git("cat-file", "--batch-check=%(objectname) %(objecttype) %(objectsize)",
                 data=b"".join(k+b"\n" for k in names))
    errors = 0
    for line in output.splitlines():
        oid, kind, size = line.split()
        if kind == b"blob" and int(size) > LIMIT:
            print(f"{names[oid].decode(errors='replace')}: {int(size):,} bytes exceeds 50 MiB", file=sys.stderr)
            errors += 1
    return bool(errors)

if __name__ == "__main__":
    sys.exit(main())
