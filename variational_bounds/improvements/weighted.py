"""Optional weighted upper bound for real XXZ dual-MPS pairs.

Use the one-site solver on small inputs or score a fixed larger witness. All
sweeps and scores here use the supplied input, with no implicit compression.
"""
from dataclasses import dataclass
from pathlib import Path

from mpdo_bounds.common import validate

import numpy as np


I = np.eye(2)
X = I[::-1]
Z = np.diag([1., -1.])
PAULI = np.stack([I, Z, X, Z @ X])
# Bit 0 records transpose parity. Bit 1 records whether a basis operator
# flips the local spin. XOR composes the two parities along a virtual path.
PARITY = np.array([0, 0, 2, 3])


@dataclass
class Witness:
    """MPO Pauli coefficients, bond charges and the two metric fields."""

    cores: list
    charges: list
    h: np.ndarray
    g: np.ndarray

    def check(self, n):
        if len(self.cores) != n or len(self.charges) != n + 1:
            raise ValueError("Wrong number of MPO tensors or charge vectors")
        if not (np.array_equal(self.charges[0], [0]) and
                np.array_equal(self.charges[-1], [1])):
            raise ValueError("Boundary charges must select a skew, spin-even MPO")
        for i, t in enumerate(self.cores):
            left, right = self.charges[i:i + 2]
            allowed = _mask(left, right)
            if t.shape != allowed.shape or np.iscomplexobj(t) or not np.isfinite(t).all():
                raise ValueError("Expected finite real Pauli coefficients")
            if t[~allowed].any():
                raise ValueError("MPO violates the charge rule")
        if any(f.shape != (n,) or not np.isfinite(f).all() or np.iscomplexobj(f)
               for f in (self.h, self.g)) or self.g[0] or self.g[-1]:
            raise ValueError("Expected two real length-N fields with g[0] = g[-1] = 0")


def _mask(left, right):
    return (left[:, None, None] ^ PARITY[None, :, None]) == right


def _operator(t):
    return np.einsum("pkr,koi->poir", t, PAULI)


CHECKPOINTS = {
    "Q_64": ("xxz64.npz", False, 0.32750298796199717),
    "Q_64_q20": ("xxz64_q20.npz", True, 0.4942809657048789),
    "T_64": ("xxz64_delta80.npz", True, 0.43707839022293254),
}


def load_witness(case="Q_64"):
    """Unpack a historical 64-site XXZ skew MPO in the real Pauli basis."""
    path = Path(__file__).with_name(CHECKPOINTS[case][0])
    with np.load(path, allow_pickle=False) as data:
        q = [np.array([0])] + np.split(data["charges"], data["shapes"].cumsum()[:-1])
        weights = data["coefficients"]
        tensors = []
        pos = 0
        for left, right in zip(q[:-1], q[1:]):
            mask = _mask(left, right)
            t = np.zeros(mask.shape)
            size = mask.sum()
            t[mask] = weights[pos:pos + size]
            pos += size
            tensors.append(t)
        if pos != len(weights):
            raise ValueError("Inconsistent coefficient count")
        w = Witness(tensors, q, data["h"], data["g"])
        w.check(len(tensors))
        return w


def _paths(fields):
    """Local entries of exp(sum_i g_i X_{i-1} Z_i X_{i+1}) as a bond-4 MPO."""
    active = [range(1 + int(v != 0)) for v in np.pad(fields, 1)]
    sites = []
    for i, g in enumerate(fields):
        entries = []
        for a in active[i]:
            for b in active[i + 1]:
                weight = np.sinh(g) if b else np.cosh(g)
                for c in active[i + 2]:
                    matrix = (X if a else I) @ (Z if b else I) @ (X if c else I)
                    entries.append((2*a + b, 2*b + c, weight * matrix))
        sites.append(entries)
    return sites


def _norm(x):
    e = np.ones((1, 1))
    for t in x:
        e = sum(t[:, i].T @ e @ t[:, i] for i in range(2))
    return np.sqrt(e.item())


def _prepare(x, y, env, w):
    x, y, env, _ = validate(x, y, env, 0.)
    n = len(x)
    if n < 4 or n % 4:
        raise ValueError("Expected a chain length divisible by four")
    w.check(n)
    for i, (u, v) in enumerate(zip(x, y)):
        sign = np.array([1., -1.]) if n//4 <= i < 3*n//4 else np.ones(2)
        if not np.array_equal(v, u * sign[:, None]):
            raise ValueError("Require y equal to the exact central Z string applied to x")
    d = np.exp(w.h[:, None] * np.array([0.5, -0.5]))
    a = [t * row[:, None] for t, row in zip(x, d)]
    c = [t / row[:, None] for t, row in zip(y, d)]
    na, nc = _norm(a), _norm(c)
    a[0] /= na
    c[0] /= nc
    return a, c, env @ env.T, na * nc


def _push(e, x, y, w, v, noise, matrix):
    """Transfer of <W x, M V y> including the traced noise legs.

    e has legs (x left, y left, V left, W left). Block the right x index
    to bound temporary storage when evaluating a high-rank fixed witness.
    """
    a, b, q, p = e.shape
    c, d, s, r = x.shape[-1], y.shape[-1], v.shape[-1], w.shape[-1]
    out = np.empty((c, d, s, r))
    right = np.einsum("ok,qkjs,ij->iqojs", matrix, v, noise).reshape(2, 2*q, 2*s)
    left = w.transpose(2, 0, 1, 3).reshape(2, p, 2*r)
    flat = e.reshape(a, -1)
    row = y.reshape(2*b, d).T.copy()
    block = max(1, 2**20 // (b * max(p, r) * max(q, s)))
    for start in range(0, c, block):
        stop = min(start + block, c)
        length = stop - start
        for i in range(2):
            tmp = x[:, i, start:stop].T @ flat
            tmp = (tmp.reshape(-1, p) @ left[i]).reshape(length, b, 2*q, r)
            z = tmp.swapaxes(2, 3).reshape(-1, 2*q) @ right[i]
            if i == 0:
                total = z
            else:
                total += z
        total = total.reshape(length, b, r, 2*s).swapaxes(2, 3)
        out[start:stop] = (row @ total.reshape(length, 2*b, s*r)).reshape(length, d, s, r)
    return out


_IDENT = I.reshape(1, 2, 2, 1)


def _contract(x, y, noise, fields, w=None, v=None):
    e = {0: np.ones((1, 1, 1, 1))}
    for i, entries in enumerate(_paths(fields)):
        nxt = {}
        first = _IDENT if w is None else _operator(w.cores[i])
        second = _IDENT if v is None else _operator(v.cores[i])
        for l, r, m in entries:
            val = _push(e[l], x[i], y[i], first, second, noise, m)
            if r in nxt:
                nxt[r] += val
            else:
                nxt[r] = val
        e = nxt
    return e[0].item()


@dataclass(frozen=True)
class Score:
    """Upper bound and real coefficients multiplying the MPO directions."""

    upper: float
    coefficients: np.ndarray
    prefactor: float
    cost: float
    target: float
    linear: np.ndarray
    gram: np.ndarray


def score(x, y, env, witness, *, reflection=False):
    """Refit the real coefficient(s) on the complete input and score the result."""
    a, c, noise, scale = _prepare(x, y, env, witness)
    g = witness.g
    directions = [witness]
    if reflection:
        # Reversal swaps virtual legs. Toggling the transpose bit on every
        # bond restores the required boundary labels without changing the MPO.
        reverse = Witness([t.T for t in witness.cores[::-1]],
                          [q ^ 1 for q in witness.charges[::-1]], witness.h, g)
        reverse.check(len(x))
        directions.append(reverse)
    cost = _contract(a, a, noise, g)
    target = _contract(c, c, noise, -g)
    linear = np.array([_contract(a, c, noise, -g, u) for u in directions])
    gram = np.zeros((len(directions), len(directions)))
    for i, u in enumerate(directions):
        for j in range(i, len(directions)):
            gram[i, j] = gram[j, i] = _contract(a, a, noise, -g, u, directions[j])
    if not (np.isfinite(gram).all() and np.isfinite(linear).all() and
            np.isfinite([cost, target, scale]).all() and cost > 0 and target > 0):
        raise FloatingPointError("Invalid weighted contractions")
    z = np.linalg.lstsq(gram, linear, rcond=None)[0]
    residual = target - 2 * linear @ z + z @ gram @ z
    if residual < 0 or not np.isfinite(residual):
        raise FloatingPointError("Cancellation in the residual. Check contractions.")
    upper = float(scale * np.sqrt(cost * residual))
    return Score(min(1., upper), z, scale, cost, target, linear, gram)


def _boundary():
    return {0: (np.ones((1, 1, 1, 1)), np.ones((1, 1, 1, 1)))}


def _advance(e, a, c, t, noise, entries, forward):
    """Move both the quadratic and the linear environments one site."""
    w = _operator(t)
    if not forward:
        a, c = a.T, c.T
        w = w.transpose(3, 1, 2, 0)
    result = {}
    for l, r, m in entries:
        if not forward:
            l, r = r, l
        gram, linear = e[l]
        u = _push(gram, a, a, w, w, noise, m)
        v = _push(linear, a, c, w, _IDENT, noise, m)
        if r in result:
            u += result[r][0]
            v += result[r][1]
        result[r] = u, v
    return result


def _local(left, right, a, c, noise, entries, mask):
    """Solve the one-site least-squares problem on the allowed coefficients."""
    indices = np.flatnonzero(mask)
    dim = len(indices)
    quadratic = np.zeros((dim, dim))
    rhs = np.zeros(dim)
    # In this order the MPS input legs disappear before the MPO operator legs.
    path = ["einsum_path", (0, 1), (0, 2), (0, 1)]
    for l, r, m in entries:
        h, u = left[l]
        k, v = right[r]
        linear = np.einsum("abp,aic,bjd,cdr->pirj", u[:, :, 0, :], a, c,
                           v[:, :, 0, :], optimize=path)
        rhs += np.einsum("pirj,koi,oj,ij->pkr", linear, PAULI, m, noise)[mask]
        gram = np.einsum("abqp,aic,bjd,cdsr->pirqjs", h, a, a, k, optimize=path)
        basis = np.einsum("koi,ou,luj,ij->ijkl", PAULI, m, PAULI, noise)
        full = np.einsum("pirqjs,ijkl->pkrqls", gram, basis, optimize=True)
        quadratic += full.reshape(mask.size, mask.size)[np.ix_(indices, indices)]
    t = np.zeros(mask.shape)
    t[mask] = np.linalg.lstsq((quadratic + quadratic.T) * .5, rhs, rcond=None)[0]
    return t


def _move_center(w, i, forward):
    """QR in each charge sector, absorbing the triangular factor next door."""
    tensor = w.cores[i] if forward else w.cores[i].T
    j = i + (1 if forward else -1)
    left, right = w.charges[i:i+2]
    if not forward:
        left, right = right, left
    rows = (left[:, None] ^ PARITY).ravel()
    mat = tensor.reshape(len(rows), len(right))
    qblocks, rblocks, charges = [], [], []
    for sector in range(4):
        a = np.flatnonzero(rows == sector)
        b = np.flatnonzero(right == sector)
        if not len(a) or not len(b):
            continue
        q, r = np.linalg.qr(mat[np.ix_(a, b)])
        block = np.zeros((len(rows), len(r)))
        block[a] = q
        qblocks.append(block)
        change = np.zeros((len(r), len(right)))
        change[:, b] = r
        rblocks.append(change)
        charges.extend([sector] * len(r))
    w.charges[max(i, j)] = np.array(charges)
    qmat = np.hstack(qblocks).reshape(len(left), 4, -1)
    rmat = np.vstack(rblocks)
    w.cores[i] = qmat if forward else qmat.T
    if forward:
        w.cores[j] = np.tensordot(rmat, w.cores[j], axes=(1, 0))
    else:
        w.cores[j] = w.cores[j] @ rmat.T


def fields(n):
    """Fixed diagonal and commuting XZX profiles used in the XXZ A witness."""
    grid = np.arange(n)
    radius = np.minimum(abs(grid - n//4 + .5), abs(grid - 3*n//4 + .5)) - .5
    h = .017 + .066 * np.exp(-radius / 6.)
    g = .23 * (radius == 0) + .06 * (radius == 1)
    g[[0, -1]] = 0.
    return h, g


def fit(x, y, env, *, bond=4, sweeps=4, seed=0, metric=None):
    """Fit a small real skew MPO with one-site sweeps and a fixed metric.

    Each sweep visits every site once. Use score() to fit the final overall
    scale, optionally on a higher-bond input carrying the same sign string.
    """
    if bond < 4 or sweeps < 1:
        raise ValueError("Use at least four virtual states and one sweep")
    n = len(x)
    if n < 4 or n % 4:
        raise ValueError("Use a multiple of four sites")
    h, g = fields(n) if metric is None else metric
    rng = np.random.default_rng(seed)
    charges = [np.array([0])] + [np.arange(bond) % 4 for _ in range(n-1)] + [np.array([1])]
    cores = []
    for q1, q2 in zip(charges[:-1], charges[1:]):
        mask = _mask(q1, q2)
        t = rng.standard_normal(mask.shape)
        t[:, 0] += np.eye(len(q1), len(q2))
        cores.append(t * mask)
    w = Witness(cores, charges, np.asarray(h), np.asarray(g))
    a, c, noise, _ = _prepare(x, y, env, w)
    entries = _paths(-w.g)
    cache = [_boundary()]
    for i in range(n - 1, 0, -1):
        _move_center(w, i, False)
        cache.append(_advance(cache[-1], a[i], c[i], cores[i], noise, entries[i], False))
    for sweep in range(sweeps):
        forward = sweep % 2 == 0
        order = range(n) if forward else range(n - 1, -1, -1)
        new = [_boundary()]
        for i in order:
            left, right = new[-1], cache.pop()
            if not forward:
                left, right = right, left
            mask = _mask(charges[i], charges[i+1])
            cores[i] = _local(left, right, a[i], c[i], noise, entries[i], mask)
            if i != order[-1]:
                _move_center(w, i, forward)
                new.append(_advance(new[-1], a[i], c[i], cores[i], noise, entries[i], forward))
        cache = new
    w.check(n)
    return w


def main():
    import argparse
    from mpdo_bounds import load_case

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", nargs="?", choices=CHECKPOINTS, const="Q_64",
                        help="Rescore an archived N=64 witness instead of fitting N=24")
    args = parser.parse_args()
    name = args.replay or "Q_24"
    x, y, env, _ = load_case(name)
    if args.replay:
        _, reflection, reference = CHECKPOINTS[name]
        result = score(x, y, env, load_witness(name), reflection=reflection)
    else:
        result = score(x, y, env, fit(x, y, env))
    print(f"{name} weighted upper bound = {result.upper:.12f}")
    print(f"Optimal coefficients = {result.coefficients}")
    if args.replay and abs(result.upper - reference) > 1e-9:
        raise ArithmeticError("Rescored witness disagrees with archived reference")


if __name__ == "__main__":
    main()
