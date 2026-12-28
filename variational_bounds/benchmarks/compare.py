"""Check the archived table or compare a fresh JSON Lines run with it."""

import argparse
import csv
import json
from math import isclose
from pathlib import Path


HERE = Path(__file__).resolve().parent
LABELS = {"Ising Z": "Z", "Ising X": "X", "XXZ A": "Q", "XXZ B": "Q", "XXZ C": "T"}


def case_id(row):
    suffix = "_q20" if row["model"] == "XXZ B" else ""
    return f'{LABELS[row["model"]]}_{row["N"]}{suffix}'


def compare(row, lower, upper):
    """Return the two losses relative to historical best and the joint decision."""
    if not (0 <= lower <= upper <= 1):
        raise ValueError(f"Invalid interval for {case_id(row)}")
    loss = max(0., float(row["L_reference"]) - lower)
    excess = max(0., upper - float(row["U_reference"]))
    return loss, excess, max(loss, excess) < 0.01


def archived():
    with (HERE / "MPDO_fidelity_benchmarks.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    table = {case_id(r): r for r in rows}
    if len(table) != len(rows) or not rows:
        raise ValueError("Missing or duplicate benchmark cases")
    for name, row in table.items():
        a, b, ok = compare(row, float(row["L_new"]), float(row["U_new"]))
        if (not isclose(a, float(row["L_shortfall"]), abs_tol=1e-14)
                or not isclose(b, float(row["U_excess"]), abs_tol=1e-14)
                or row["both"] != ("Pass" if ok else "Fail")):
            raise ValueError(f"Inconsistent archived comparison for {name}")
    return table


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path, nargs="?", help="JSON Lines from a two-sided run")
    args = p.parse_args()
    table = archived()
    if args.run:
        with args.run.open() as f:
            results = [json.loads(line) for line in f if line.strip()]
        if not results or len({r["case"] for r in results}) != len(results):
            p.error("Supply one result per case and at least one case.")
        if any("lower" not in r or "upper" not in r for r in results):
            p.error("Comparison requires both endpoints.")
    else:
        results = [dict(case=k, preset="archive", lower=float(v["L_new"]),
                        upper=float(v["U_new"])) for k, v in table.items()]

    print("Case        Preset       L         U      L loss    U excess  Test")
    passed = 0
    for result in results:
        key, label = result["case"], result["preset"]
        lo, hi = result["lower"], result["upper"]
        loss, excess, ok = compare(table[key], lo, hi)
        print(f"{key:11} {label:8} {lo:9.6f} {hi:9.6f} {loss:9.6f} {excess:9.6f}"
              f"   {'Pass' if ok else 'Fail'}")
        passed += int(ok)
    print(f"{passed}/{len(results)} within 0.01 on both sides of the historical interval.")


if __name__ == "__main__":
    main()
