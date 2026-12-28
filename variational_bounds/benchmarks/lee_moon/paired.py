"""Sequential equal-CPU comparison on a single pinned worker.

Liu-Zou uses the prespecified circuit and product schedules below. Lee-Moon
gets the same *measured process CPU seconds*. It scores all poles at low
rank, then spends the rest of the budget increasing the solution rank.
A completed update of one pole may replace that pole only if it improves
the objective and is inside the deadline. All diagnostic calls and setup
from the shared, already loaded MPS are charged. The last unfinished
update is discarded. No reference fidelities or old witnesses are loaded.
"""
import argparse
import json
from base import np, read, record, stats, time0
from mpdo_bounds import upper_bound, lower_bound, STANDARD_STAGES
from ladder import expand
from lm import solve, seed, audit, coefficients
from cross import full_cross

# Each case specifies the LZ circuit, LZ upper stages, LM cross bond cap,
# cutoff, number of poles and (solution bond cap, one-way sweeps) ladder.
SCHEDULE = {
    10: (
        dict(memory=3, sweeps=(12, 6, 4), b_train=6, b_eval=(7, 8), chi=16, cap=32),
        ((6, 6, 8, 4), (12, 10, 12, 4), (16, 14, 16, 4), (24, 20, 18, 4), (32, 26, 22, 6)),
        32, 1e-7, 18,
        [(6, 12), (12, 10), (16, 8), (20, 8), (24, 8)],
    ),
    24: (
        dict(memory=4, sweeps=(48, 24, 16), b_train=8, b_eval=(10, 11), chi=18, cap=36),
        STANDARD_STAGES,
        16, 1e-10, 26,
        [(6, 12), (12, 12), (16, 10), (20, 8), (24, 8)],
    ),
    128: (
        dict(memory=3, sweeps=(12, 8, 5), b_train=7, b_eval=(8, 9), chi=12, cap=24),
        STANDARD_STAGES[:2],
        12, 1e-12, 30,
        [(6, 8), (10, 10), (14, 8), (18, 8), (20, 8), (24, 6)],
    ),
}


def matched_lz(n):
    x, y, e, theta = read(n)
    cfg, stages, *_ = SCHEDULE[n]
    time0()
    lo = lower_bound(x, y, e, theta=theta, **cfg)
    t = stats()
    hi = upper_bound(x, y, e, theta=theta, stages=stages)
    record(n=n, phase='LZ', theta=theta, lower=lo.raw, upper=hi.raw, corrected=[lo.value, hi.value],
        lower_cpu=t['cpu'], error_gate=lo.orthogonality_error, upper_stages=[vars(s) for s in hi.history])


# A numerical replay uses archived work counts only. Time is measured but
# never used as a stopping condition and the output has a distinct phase.
REPLAY_UPDATES = {10: 58, 24: 84, 128: 68}


def matched_lm(n, limit, max_updates=None):
    x, y, e, theta = read(n)
    _, _, D, ell, r, stages = SCHEDULE[n]
    time0()
    A, scale, w = full_cross(x, y, e, D, 2)
    norm, err, c, a = coefficients(ell, r)
    meta = dict(n=n, method='LM', D=D, ell=ell, r=r,
                limit=limit if max_updates is None else None, theta=theta, hs=scale, eps=err)
    record(**meta, phase='setup')
    keep = [None] * r
    obj = np.zeros(r)
    ranks = np.zeros(r, dtype=int)
    updates = np.ones(r)
    cnt = 0
    last = None
    for level, (chi, passes) in enumerate(stages):
        env = None
        # The complete first solution is continued in shift from large to
        # small. Then refine largest measured contributions first.
        order = list(range(r - 1, -1, -1)) if level == 0 else list(np.argsort(-a * obj))
        for j in order:
            j = int(j)
            if cnt == max_updates or stats()['cpu'] >= limit:
                break
            if level:
                X = expand(keep[j], chi)
                env = None
            elif j == r - 1:
                X = seed(w, chi)
            val, vals, diag, env = solve(A, X, e, c[j], passes, 1e-06, env)
            auditerr = abs(audit(A, X, e, c[j]) / val - 1)
            elapsed = stats()
            if elapsed['cpu'] > limit:
                break
            if not np.isfinite(auditerr) or auditerr > 0.001:
                raise ArithmeticError('failed pole rescore')
            rel = abs(1 - vals[-2] / vals[-1])
            if val >= obj[j]:
                keep[j] = X.copy()
                obj[j] = val
                ranks[j] = chi
                updates[j] = rel
            cnt += 1
            complete = bool(np.all(ranks))
            estimate = scale * norm * (1 + a @ obj) if complete else None
            checkpoint = dict(phase='LM', level=level, chi=chi, pole=j,
                term=scale * norm * a[j] * val, estimate=estimate, auditerr=auditerr,
                relative_update=rel, hist=vals, shift=c[j], weight=a[j], fallback=diag[0],
                nonconverged=int(sum(updates >= 1e-06)), ranks=ranks.tolist(),
                count=cnt)
            elapsed = stats()
            if elapsed['cpu'] > limit:
                break
            last = dict(**meta, **checkpoint, **elapsed)
            print(json.dumps(last), flush=True)
        else:
            continue
        break
    if last is None or last['estimate'] is None:
        raise RuntimeError('No complete estimate in this budget')
    if max_updates is not None:
        if cnt != max_updates:
            raise RuntimeError("The schedule ended before the requested checkpoint.")
        print(json.dumps(dict(last, phase="replay_finish", target_updates=cnt)), flush=True)
    else:
        print(json.dumps(dict(last, phase="finish", with_discarded_trial=stats()["cpu"])), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("n", type=int, choices=tuple(SCHEDULE))
    parser.add_argument("lz_log", type=str, nargs="?", help="LZ log that determines the budget")
    parser.add_argument("--replay", action="store_true", help="Stop LM at the published update count")
    args = parser.parse_args()
    if args.replay:
        if args.lz_log:
            parser.error("A replay uses only the update count. Omit the LZ log.")
        matched_lm(args.n, float("inf"), REPLAY_UPDATES[args.n])
    elif args.lz_log:
        with open(args.lz_log) as f:
            source = json.loads(f.readline())
        if source["n"] != args.n or source["phase"] != "LZ":
            parser.error("Expected the same-size LZ log.")
        matched_lm(args.n, source["cpu"])
    else:
        matched_lz(args.n)
