"""Line-oriented human display. Only operator-entered data and opaque snapshots go to the guest."""
import argparse
from pathlib import Path
from .transport import Terminal, restore, save

STATUS = ("ok", "invalid input", "stale or conflicting revision", "type mismatch",
          "unavailable object", "limit reached", "overflow", "clarification needed")
TYPES = ("unknown", "signed integer", "hundredths", "day", "category")
TELEMETRY = {
    "CANDIDATE", "ROW", "ORIGIN", "GEN_WORK", "SEARCH", "SEARCH_ACTION", "CONSTRUCTION",
    "MEMORY_OPTION", "MEMORY_ROW", "MEMORY_POLICY", "SOURCE_ALLOCATION", "DISCOVERY_WORK",
    "FINAL_WORK", "ACTION_COUNTS", "COUNTERFACT_ROW", "SKIP", "SURVIVORS", "BUDGET_WORK",
    "OPTION_ROW", "ACTION_OPTION", "TRIAL", "EXEC", "TOTAL", "REVIEW_PROBE"
}


def status(code):
    return STATUS[code] if 0 <= code < len(STATUS) else f"status {code}"


def display(lines, raw=False):
    for line in lines:
        if raw or not line:
            print(line)
            continue
        tag, *fields = line.split()
        if tag in TELEMETRY or tag.endswith("_TICKS"):
            continue
        if tag == "QUESTION":
            i, x, y, acc, last, kind, nxt = map(int, fields)
            print(f"Example {i + 1}   X={x}   Y={y}   ACC={acc}   LAST={last}")
            if kind:
                carry = "ACC" if kind == 1 else "LAST"
                print(f"Then set {carry} to that result and X to {nxt}. Keep the other inputs.")
            print("What should the final result be?  /answer N   /answer overflow   /unknown")
        elif tag == "GENERATE":
            print(f"Generated {fields[1]} proposals.")
        elif tag == "COUNTERFACT":
            print("Checking an alternative to the shared prediction.")
        elif tag == "READY":
            print("A proposal fits the examples.  /confirm   /cancel   /memory")
        elif tag in ("REUSE", "INSTALL"):
            verb = "Reused" if tag == "REUSE" else "Installed"
            print(f"{verb} slot {fields[0]}, revision {fields[1]}.")
        elif tag == "ABSTAIN":
            print(f"No installation. Guest reported {status(int(fields[0]))}.")
        elif tag == "TABLE":
            table, revision, count, *types = map(int, fields)
            print(f"Table {table}, revision {revision}, {count} rows")
            print("   |   ".join(TYPES[t] for t in types))
        elif tag == "ENTRY":
            print("   |   ".join(fields))
        elif tag in ("CELL_RESULT", "CELL_EVENT"):
            cell, rev, code, result = map(int, fields[:4])
            prefix = "Updated" if tag == "CELL_EVENT" else "Evaluated"
            print(f"{prefix} cell {cell}, revision {rev}  →  {result if not code else status(code)}")
        elif tag == "CELL_COUNTEREXAMPLE":
            cell, actual, value, expected, target = map(int, fields)
            print(f"Cell {cell} returned {value if not actual else status(actual)}. "
                  f"You supplied {target if not expected else status(expected)}. Check the rule or answer.")
        elif tag == "DONE":
            code = int(fields[0])
            if code:
                print(f"Guest status {code} ({status(code)}).")
        else:
            print(line)


def console(image, raw=False):
    with Terminal(image) as t:
        print(t.transcript[0]["line"])
        print("Guest commands  /help     Files  :save FILE   :open FILE     Display  :raw   :brief     Exit  :quit")
        while True:
            try:
                line = input("reflex> ")
            except EOFError:
                return
            if line == ":quit":
                return
            if line in (":raw", ":brief"):
                raw = line == ":raw"
                continue
            if not line:
                continue
            try:
                if line.startswith(":save "):
                    path = Path(line[6:]).expanduser()
                    data = save(t)
                    with path.open("xb") as f:
                        f.write(data)
                    print(f"Saved {len(data)} bytes to {path}")
                elif line.startswith(":open "):
                    with Path(line[6:]).expanduser().open("rb") as f:
                        data = f.read(65537)
                    if not 4 <= len(data) <= 65536:
                        raise ValueError("invalid workspace size")
                    display(restore(t, data), raw)
                elif len(line) > 1024 or not line.isascii() or not line.isprintable():
                    print("Please enter 1 to 1024 printable ASCII characters.")
                else:
                    display(t.request(line), raw)
            except (OSError, ValueError) as error:
                print(error)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--raw", action="store_true")
    args = parser.parse_args()
    console(args.image, args.raw)
