"""Independent, path-based filesystem expectations. No guest program or VM opcodes are interpreted here."""
from hashlib import sha256
from pathlib import PurePosixPath
from .cases import layout


def joined(parent, name):
    return str(PurePosixPath(parent) / name)


def ancestors(path):
    p = PurePosixPath(path)
    return {str(p), *(str(a) for a in p.parents)}


def _apply(law, files, places, directories):
    first_payload = {}
    high_version = {}
    for f in files:
        first_payload.setdefault(f["content"], f["name"])
        high_version[f["group"]] = max(high_version.get(f["group"], -1), f["version"])
    for f in files:
        original = f["name"]
        parent, name = places.get(original, (f["parent"], original))
        if law in ("project", "date", "type"):
            parent = joined("/", f[law])
        elif law == "nested_project_date":
            parent = joined(joined("/", f["project"]), f["date"])
        elif law == "versions":
            parent = "/current" if f["version"] == high_version[f["group"]] else "/archive"
        elif law == "duplicates":
            parent = "/originals" if first_payload[f["content"]] == original else "/duplicates"
        elif law == "group_rename":
            parent = joined("/", f["type"])
        elif law != "rename":
            raise ValueError(law)
        if law in ("rename", "group_rename"):
            name = f["project"] + "-" + original
        places[original] = parent, name
        directories.update(ancestors(parent))


def expected(case, arrival_count=0, previous=None, previous_arrivals=0):
    initial, arrivals = layout(case)
    previous = case.previous if previous is None else getattr(previous, "law", previous)
    if not 0 <= previous_arrivals <= arrival_count <= len(arrivals):
        raise ValueError("invalid arrival range")
    files = initial[:]
    places = {}
    directories = {"/"}
    for f in files:
        directories.update(ancestors(f["parent"]))
    if previous:
        _apply(previous, files, places, directories)
        for f in arrivals[:previous_arrivals]:
            files.append(f)
            directories.update(ancestors(f["parent"]))
            _apply(previous, files, places, directories)
    _apply(case.law, files, places, directories)
    for f in arrivals[previous_arrivals:arrival_count]:
        files.append(f)
        directories.update(ancestors(f["parent"]))
        _apply(case.law, files, places, directories)
    return files, {name: joined(*parts) for name, parts in places.items()}, directories


def audit_state(case, session, arrival_count=0, previous=None, previous_arrivals=0):
    files, paths, dirs = expected(case, arrival_count, previous, previous_arrivals)
    actual = session.snapshot()
    actual_files = [r for r in actual if r["kind"] == "file"]
    actual_dirs = {r["path"] for r in actual if r["kind"] == "dir"}
    by_name = {r["original"]: r for r in actual_files}
    same_files = len(actual_files) == len(files) and set(by_name) == set(paths)
    correct_paths = sum(1 for name, path in paths.items() if by_name.get(name, {}).get("path") == path)
    digest_ok = same_files and all(sha256(by_name[f["name"]]["content"]).digest() == sha256(f["content"]).digest() for f in files)
    metadata_ok = same_files and all(by_name[f["name"]][k] == f[k] for f in files for k in ("project","date","type","group","version"))
    directory_ok = actual_dirs == dirs
    return dict(success=bool(digest_ok and metadata_ok and directory_ok and correct_paths == len(files)),
                preservation=bool(digest_ok and metadata_ok), directory_ok=directory_ok,
                paths_correct=correct_paths, files_expected=len(files),
                differing_paths={k: [by_name.get(k, {}).get("path"), v] for k, v in paths.items()
                                  if by_name.get(k, {}).get("path") != v},
                extra_dirs=sorted(actual_dirs - dirs), missing_dirs=sorted(dirs - actual_dirs))


def verify(case, session, previous=None, previous_arrivals=0):
    """Clone and restart after construction, inject two real arrivals and rescore after each."""
    first = audit_state(case, session, previous_arrivals, previous, previous_arrivals)
    clone = type(session).load(session.dump())
    _, arrivals = layout(case)
    events_before = clone.events
    states = []
    statuses = []
    for i, f in enumerate(arrivals[previous_arrivals:previous_arrivals+2], 1):
        statuses.append(clone.arrive(f)[0])
        states.append(audit_state(case, clone, previous_arrivals+i, previous, previous_arrivals))
    event_count = clone.events - events_before
    future = len(states) == 2 and statuses == [0,0] and event_count == 2 and all(r["success"] for r in states)
    return dict(success=bool(first["success"] and future), initial=first["success"], future=future,
                preservation=all(r["preservation"] for r in [first, *states]), events=event_count,
                statuses=statuses, initial_state=first, future_states=states)
