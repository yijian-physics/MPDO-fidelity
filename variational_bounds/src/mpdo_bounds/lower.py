"""A tied sequential-circuit lower bound for real dephasing purifications."""

from dataclasses import dataclass, field
from operator import index

import numpy as np
import scipy.linalg as la

from . import _lower_train as train
from .common import validate


@dataclass
class LowerResult:
    """A fitted prefix with an analytically optimized terminal unitary.

    The selected prefix consists of N - b_eval square orthogonal matrices.
    `raw` is its full-input score before the angle correction. `scores` maps
    each evaluated terminal width to its corrected bound. The compressed
    training score is diagnostic only and need not bound the input fidelity.
    """

    value: float
    raw: float
    gates: tuple[np.ndarray, ...] = field(repr=False)
    memory: int
    b_eval: int
    orthogonality_error: float
    pilot_sites: tuple[int, ...]
    training_score: float
    scores: dict[int, float]


def _env_power(env, count):
    product = np.ones((1, 1))
    for _ in range(count):
        product = np.kron(product, env)
    return product


def _left(chain):
    block = np.ones((1, 1))
    for a in chain:
        block = (block @ a.reshape(len(a), -1)).reshape(-1, a.shape[-1])
    return block


def _right(chain):
    block = np.ones((1, 1))
    for a in reversed(chain):
        block = (a @ block).reshape(len(a), -1)
    return block


def _advance(block, x, y, env, gate, rows, cols, unpack):
    """Consume one site without truncating the paired input MPS bonds."""
    r = len(gate) // 2
    h = len(rows)
    a, b = x.shape[-1], y.shape[-1]
    out = np.zeros((a, b, h))
    local = np.einsum("eixj,sx->seij", gate.reshape(2, r, 2, r), env, optimize=True)
    for s in (0, 1):
        tmp = (x[:, s, :].T @ block.reshape(len(x), -1)).reshape(a, len(y), h)
        paired = (y[:, s, :].T @ tmp).reshape(a*b, h)
        g0, g1 = local[s]
        # Unpack only a batch of symmetric memory blocks at a time.
        for j in range(0, len(paired), 384):
            batch = slice(j, j + 384)
            z = paired[batch][:, unpack].copy(order="C")
            moved = g0 @ z @ g0.T + g1 @ z @ g1.T
            out.reshape(a*b, h)[batch] += moved[:, rows, cols]
    return out


def _terminal(block, x_tail, y_tail, env, unpack):
    """Trace norm of Z in (suffix, memory) order, a common basis permutation."""
    q = 1 << len(x_tail)
    r = len(unpack)
    a, b = _right(x_tail), _right(y_tail)
    weights = (a[:, None, :] * b[None, :, :]).reshape(-1, q)
    packed = weights.T @ block.reshape(len(weights), -1)
    vectors = _env_power(env, len(x_tail))
    projectors = (vectors[:, :, None] * vectors[:, None, :]).reshape(q, q*q)
    z = projectors.T @ packed[:, unpack].reshape(q, -1)
    z = z.reshape(q, q, r, r).transpose(0, 2, 1, 3).reshape(q*r, q*r)
    if np.linalg.norm(z - z.T) > 1e-10:
        raise ArithmeticError("The terminal contraction lost symmetry.")
    eigenvalues = la.eigvalsh(z.T, driver="evd", overwrite_a=True)
    raw = float(np.abs(eigenvalues).sum())
    if not np.isfinite(raw) or raw > 1 + 1e-9:
        raise ArithmeticError("The full-input lower bound is outside [0, 1].")
    return min(1.0, raw)


def _full_scores(x, y, env, gates, memory, widths):
    """Score all requested prefixes with one forward sweep on the full MPS."""
    r = 1 << memory
    rows, cols = np.tril_indices(r)
    unpack = np.empty((r, r), dtype=int)
    unpack[rows, cols] = unpack[cols, rows] = np.arange(len(rows))

    a, b = _left(x[:memory]), _left(y[:memory])
    vectors = _env_power(env, memory)
    weights = (a[:, :, None] * b[:, None, :]).reshape(r, -1)
    packed = weights.T @ (vectors[:, rows] * vectors[:, cols])
    block = packed.reshape(a.shape[1], b.shape[1], len(rows))

    scores = {}
    used = 0
    for width in sorted(widths, reverse=True):
        while used < len(x) - width:
            i = memory + used
            block = _advance(block, x[i], y[i], env, gates[used], rows, cols, unpack)
            used += 1
        start = memory + used
        scores[width] = _terminal(block, x[start:], y[start:], env, unpack)
    return scores


def _check_gates(gates, memory):
    size = 2 << memory
    identity = np.eye(size)
    error = 0.0
    for gate in gates:
        if gate.shape != (size, size) or not np.isrealobj(gate):
            raise ValueError(f"Each gate must be a real {size} by {size} matrix.")
        defect = np.linalg.norm(gate.T @ gate - identity)
        if not np.isfinite(defect) or defect > 1e-10:
            raise ValueError("The supplied gates are not orthogonal to tolerance.")
        error = max(error, float(defect))
    return error


def score_circuit(x, y, env, gates, memory):
    """Rescore a real tied circuit with no input truncation or angle correction.

    The terminal register has N - len(gates) qubits. Dropping gates from the
    end of a fitted prefix enlarges that register at exponential readout cost.
    """
    x, y, env, _ = validate(x, y, env, 0.0)
    memory = index(memory)
    width = len(x) - len(gates)
    if not 1 <= memory <= width:
        raise ValueError("Require 1 <= memory <= N - len(gates).")
    gates = tuple(np.asarray(g) for g in gates)
    _check_gates(gates, memory)
    return _full_scores(x, y, env, gates, memory, (width,))[width]


def lower_bound(
    x, y, env, *, theta=0.0, memory=4, sweeps=(48, 24, 16),
    b_train=8, b_eval=(10, 11), chi=18, cap=36, pilot=False,
):
    """Optimize a tied circuit and return a lower bound on root fidelity.

    Supply real normalized open-boundary MPS x, y and a common 2 by 2 array
    of local environment vectors. `theta` bounds the total input angle error
    in radians. See pages 2–4 and 8 of the note.

    Entry j of `sweeps` trains at memory + j qubits, embedding the preceding
    gates at each step. `chi` and `cap` truncate only the training inputs and
    cross MPO, respectively. `b_train` sets the terminal width during fitting.
    `b_eval` is one width or a sequence of widths for full-input scoring.
    The optional four-site pilot requires four initial memory qubits and
    at least eight terminal qubits during training.

    For a small chain of at least four spins use memory=1, sweeps=(2, 1),
    b_train=3 and b_eval=(3, 4). The terminal eigensolve is exponential in b.
    """
    x, y, env, theta = validate(x, y, env, theta)
    memory, b_train, chi, cap = map(index, (memory, b_train, chi, cap))
    sweeps = tuple(map(index, sweeps))
    widths = (index(b_eval),) if np.isscalar(b_eval) else tuple(map(index, b_eval))
    n = len(x)
    if not sweeps or min(sweeps) < 0 or min(chi, cap, memory) < 1:
        raise ValueError("Use positive memory and caps, and nonnegative sweep counts.")
    if (not widths or memory + len(sweeps) - 1 > b_train
            or b_train > min(widths) or max(widths) > n):
        raise ValueError("Require final memory <= b_train <= each b_eval <= N.")
    if pilot and (memory != 4 or b_train < 8):
        raise ValueError("The four-site pilot requires memory=4 and b_train >= 8.")

    mpo = train.cross_mpo(x, y, env, chi, cap)
    if pilot:
        gates, sites = train.pilot_start(mpo)
        gates = gates[:n - b_train]
    else:
        gates = [np.eye(2 << memory) for _ in range(n - b_train)]
        sites = ()
    for j, count in enumerate(sweeps):
        if j:
            gates = train.lift(gates)
        k = memory + j
        gates = train.fit_stage(mpo, gates, k, count)

    defect = _check_gates(gates, k)
    target = train.training_score(mpo, gates, k)
    raw = _full_scores(x, y, env, gates, k, widths)
    best = max(raw, key=raw.get)
    scores = {}
    for b, value in raw.items():
        angle = np.arccos(value) + theta
        scores[b] = 0.0 if angle >= np.pi / 2 else float(np.cos(angle))
    return LowerResult(
        value=scores[best], raw=raw[best], gates=tuple(gates[:n - best]), memory=k,
        b_eval=best, orthogonality_error=defect, pilot_sites=sites,
        training_score=target, scores=scores,
    )
