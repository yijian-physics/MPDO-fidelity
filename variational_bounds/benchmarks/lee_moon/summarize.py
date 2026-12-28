"""Recompute the fidelity, error bounds and per-pole diagnostics after run.py."""

import argparse
import csv
import json
import math
from pathlib import Path

from base import DATA, np
from lm import coefficients, dense


def rows(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]


def write_table(path, items):
    fields = list(dict.fromkeys(k for row in items for k in row))
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(items)


def paired(folder, n):
    z, = rows(folder / f"pair{n}LZ")
    history = rows(folder / f"pair{n}LM")
    last = history[-1]
    if last["phase"] != "finish" or last["cpu"] > z["cpu"] + 1e-9:
        raise ValueError(f"Unfinished or over-budget pair for N={n}")
    assert last["n"] == z["n"] == n and last["limit"] == z["cpu"]
    t = z["theta"]
    a, b = z["lower"], z["upper"]
    mid, est = (a + b) / 2, last["estimate"]
    lo = max(0.0, math.cos(math.acos(a) + t))
    hi = math.cos(max(0.0, math.acos(b) - t))
    assert 0 <= lo <= a + 1e-14 and a <= b and b <= hi + 1e-14 and hi <= 1

    # Reconstruct the estimate independently using the best completed
    # objective at each shift. Restore the constant term in the expansion.
    stages = [s for s in history if s["phase"] == "LM"]
    best = {}
    for p in stages:
        j = p["pole"]
        if j not in best or p["term"] >= best[j]["term"]:
            best[j] = p
    assert set(best) == set(range(last["r"]))
    norm, _, shifts, weights = coefficients(last["ell"], last["r"])
    scale = norm * last["hs"]
    assert abs(est - scale - sum(p["term"] for p in best.values())) < 2e-12
    assert sum(p["relative_update"] >= 1e-6 for p in best.values()) == last["nonconverged"]
    row = dict(
        N=n, LZ_cpu_s=z["cpu"], LM_cpu_s=last["cpu"],
        LM_cpu_with_discarded_s=last["with_discarded_trial"], LZ_lower_cpu_s=z["lower_cpu"],
        LZ_peak_MiB=z["rss_mb"], LM_peak_MiB=last["rss_mb"],
        LZ_wall_s=z["wall"], LM_wall_s=last["wall"], F_L=a, F_U=b,
        midpoint=mid, LM_estimate=est, midpoint_abs_error_max=(b - a) / 2,
        LM_abs_error_min=max(0.0, a - est, est - b),
        LM_abs_error_max=max(abs(a - est), abs(b - est)),
        LM_relative_error_min=max(0.0, 1 - est / a if a else 0.0, est / b - 1 if b else 0.0),
        input_theta=t, physical_L=lo, physical_U=hi,
        D=last["D"], ell=last["ell"], r=last["r"],
        solution_chi_min=min(last["ranks"]), solution_chi_max=max(last["ranks"]),
        LM_poles_unconverged=last["nonconverged"],
        LM_solve_fallbacks=sum(p["fallback"] for p in stages),
        LM_max_recheck=max(p["auditerr"] for p in stages),
        LZ_orthogonality=z["error_gate"],
        LZ_reverse_max=max(p["reverse_error"] for p in z["upper_stages"]),
    )
    if n == 10:
        singular = np.load(DATA / "spectrum_10.npy")
        exact = float(singular.sum())
        rational, ref = dense(singular, last["hs"], last["ell"], last["r"])
        assert a <= exact <= b
        row.update(
            exact_F=exact, rational_exact=rational,
            midpoint_error_actual=abs(mid - exact), LM_error_actual=abs(est - exact),
            LM_error_rational=abs(rational - exact), LM_error_solver=abs(rational - est),
        )
    details = []
    for j, p in sorted(best.items()):
        objective = p["hist"][-1]
        assert math.isclose(p["shift"], shifts[j], rel_tol=1e-11)
        assert math.isclose(p["term"], scale * weights[j] * objective, rel_tol=1e-11)
        d = dict(N=n, pole=j, c=p["shift"], weight=p["weight"], chi=p["chi"],
                 sweeps=len(p["hist"]), objective=objective, weighted_term=p["term"],
                 relative_change=p["relative_update"],
                 converged_1e_6=int(p["relative_update"] < 1e-6), audit=p["auditerr"])
        if n == 10:
            d.update(exact_pole=ref[j], fraction=objective / ref[j])
            assert d["fraction"] <= 1 + 1e-8
        details.append(d)
    return row, details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="run directory with pair*LZ and pair*LM logs")
    args = parser.parse_args()
    data, details = [], []
    for n in (10, 24, 128):
        if not (args.folder / f"pair{n}LZ").exists():
            continue
        row, poles = paired(args.folder, n)
        print(f"N={n}: LZ [{row['F_L']:.8f}, {row['F_U']:.8f}], "
              f"LM {row['LM_estimate']:.8f}, "
              f"{row['LM_poles_unconverged']}/{row['r']} poles above tolerance")
        data.append(row)
        details.extend(poles)
    if not data:
        parser.error("No matched pairs found.")
    write_table(args.folder / "matched.csv", data)
    write_table(args.folder / "pole_details.csv", details)


if __name__ == "__main__":
    main()
