"""Command-line runner for the supplied fidelity benchmarks."""

import argparse
from dataclasses import asdict
import json

from . import CASES, EXTENDED_STAGES, STANDARD_STAGES, load_case, lower_bound, upper_bound


def _lower_settings(case, full):
    if not full:
        yield dict(memory=2, sweeps=(3, 2), b_train=4, b_eval=(4, 5), chi=6, cap=8)
        return
    long_xxz = case in ("Q_64", "Q_64_q20", "T_64")
    yield dict(pilot=long_xxz)
    if long_xxz:
        # Independent restart at the larger training caps on page 8.
        yield dict(pilot=True, chi=22, cap=52, b_train=9, sweeps=(72, 36, 24))


def _upper_stages(case, full):
    if not full:
        return ((4, 4, 6, 2),)
    if case in ("Z_64", "Q_64"):
        return EXTENDED_STAGES
    if case == "T_64":
        return EXTENDED_STAGES[:5]
    return STANDARD_STAGES


def run_case(case, *, full=False, side="both"):
    """Train, rescore and return JSON-compatible diagnostics for one case."""
    if side not in ("lower", "upper", "both"):
        raise ValueError("Choose lower, upper or both.")
    x, y, env, theta = load_case(case)
    result = dict(case=case, preset="full" if full else "quick", theta=theta)
    if side in ("both", "lower"):
        trials = []
        for settings in _lower_settings(case, full):
            fit = lower_bound(x, y, env, theta=theta, **settings)
            trials.append(dict(
                value=fit.value, raw=fit.raw, scores=fit.scores, memory=fit.memory,
                b_eval=fit.b_eval, pilot_sites=fit.pilot_sites,
                orthogonality_error=fit.orthogonality_error,
                training_score=fit.training_score, overrides=settings,
            ))
        result["lower_runs"] = trials
        result["lower"] = max(t["value"] for t in trials)
    if side in ("both", "upper"):
        stages = _upper_stages(case, full)
        fit = upper_bound(x, y, env, theta=theta, stages=stages)
        result["upper"] = fit.value
        result["upper_stage"] = fit.stage
        result["stages"] = stages
        result["upper_history"] = [asdict(s) for s in fit.history]
    if side == "both" and result["lower"] > result["upper"] + 1e-8:
        raise ArithmeticError("The endpoints cross. Inspect the numerical diagnostics.")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=tuple(CASES) + ("all",), nargs="?", default="X_24")
    parser.add_argument("--full", action="store_true", help="Use the full schedule on page 8.")
    parser.add_argument("--side", choices=("lower", "upper", "both"), default="both")
    options = parser.parse_args()
    cases = CASES if options.case == "all" else (options.case,)
    for case in cases:
        result = run_case(case, full=options.full, side=options.side)
        print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
