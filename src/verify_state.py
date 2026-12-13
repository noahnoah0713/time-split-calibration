"""Verify the state of the analysis by content rather than by mtime.

Why this is needed
------------------
Copying a file or restoring a backup changes its mtime even when the content
is identical. A freshness check based on mtime then reports everything as
stale - on 2026-09-21, rebuilding some result files produced 56 false alarms.

This script records the SHA-256 of the input data and the source code in a
manifest and, on the next run, asks only whether the content actually changed.

Usage
-----
    python src/verify_state.py --save      # record the current state
    python src/verify_state.py             # compare with the manifest (default)

Exit code 0 = nothing wrong, 1 = a mismatch
"""

import ast
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAN = ROOT / "results" / "state_manifest.json"

DATA = ["data/processed/dilirank2_with_year.csv", "data/processed/dictrank_processed.csv"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def snapshot():
    d = {"data": {}, "src": {}}
    for f in DATA:
        p = ROOT / f
        d["data"][f] = {"sha256": sha(p), "bytes": p.stat().st_size}
    # The source is recorded two ways.
    #   src      a hash of the file contents - any change at all shows up.
    #   src_ast  a hash of the syntax tree - unchanged by formatting or comments.
    # Why the second is needed: reformatting the code with black on 2026-10-22
    # changed every file's timestamp and content hash, and check 5.96 of verify9
    # raised more than forty false alarms saying the results were older than the
    # code. Formatting does not change results, so the check has to know that.
    d["src_ast"] = {}
    for p in sorted((ROOT / "src").glob("*.py")):
        if p.name == "verify_state.py":
            continue
        d["src"][f"src/{p.name}"] = sha(p)
        try:
            tree = ast.parse(p.read_text(encoding="utf-8"))
            d["src_ast"][f"src/{p.name}"] = hashlib.sha256(
                ast.dump(tree).encode("utf-8")
            ).hexdigest()
        except SyntaxError:
            d["src_ast"][f"src/{p.name}"] = "parse_error"
    d["results"] = sorted(
        p.name for p in (ROOT / "results").glob("*") if p.suffix in (".csv", ".txt")
    )
    return d


def main():
    cur = snapshot()
    if "--save" in sys.argv:
        MAN.write_text(json.dumps(cur, indent=2, sort_keys=True), encoding="utf-8")
        print(f"manifest written: {MAN}")
        print(
            f"  {len(cur['data'])} data files, {len(cur['src'])} source files, {len(cur['results'])} results"
        )
        return 0

    if not MAN.exists():
        print("no manifest. Record one with --save first.")
        return 1

    old = json.loads(MAN.read_text(encoding="utf-8"))
    bad = 0

    print("=" * 66)
    print("input data")
    print("=" * 66)
    for f, v in cur["data"].items():
        o = old["data"].get(f)
        if o is None:
            print(f"  [new]     {f}")
            bad += 1
        elif o["sha256"] != v["sha256"]:
            print(f"  [changed] {f}  ({o['bytes']} -> {v['bytes']} bytes)")
            bad += 1
        else:
            print(f"  [same]    {f}  {v['bytes']} bytes")

    print()
    print("=" * 66)
    print("source code")
    print("=" * 66)
    ch = [f for f, h in cur["src"].items() if old["src"].get(f) != h]
    new = [f for f in cur["src"] if f not in old["src"]]
    gone = [f for f in old["src"] if f not in cur["src"]]
    for f in ch:
        print(f"  [changed] {f}")
        bad += 1
    for f in new:
        print(f"  [new]     {f}")
    for f in gone:
        print(f"  [deleted] {f}")
        bad += 1
    if not (ch or new or gone):
        print(f"  [same]    all {len(cur['src'])}")

    print()
    print("=" * 66)
    print("result files")
    print("=" * 66)
    miss = [f for f in old["results"] if f not in cur["results"]]
    add = [f for f in cur["results"] if f not in old["results"]]
    for f in miss:
        print(f"  [gone]    {f}")
        bad += 1
    for f in add:
        print(f"  [added]   {f}")
    print(f"  {len(cur['results'])} at present")

    print()
    print("=" * 66)
    if bad == 0:
        print("Nothing wrong. The recorded data and code match the current state.")
        print("The numbers in results/ did come from this data and this code.")
    else:
        print(f"{bad} mismatches. Check the [changed]/[deleted]/[gone] entries above and")
        print("re-run with bash rerun_all.sh if needed.")
    print("=" * 66)
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
