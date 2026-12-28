"""Training on the compressed cross MPO (pages 2–4 of the note).

An MPO tensor has indices (left, e * 2 + e', right). A gate has row
(d, new memory) and column (e, old memory). The emitted bit d is traced.
"""

import numpy as np
import scipy.linalg as la

from .common import compress


def cross_mpo(x, y, env, chi, cap):
    """Truncate the inputs and then M = B.T @ Y, preserving its scale."""
    hx = compress(x, chi)
    hy = compress(y, chi)
    local = np.einsum("si,sj->sij", env, env).reshape(2, 4)
    mpo = []
    for a, b in zip(hx, hy):
        pair = np.einsum("aic,bid->abicd", a, b).reshape(len(a) * len(b), 2, -1)
        mpo.append(local.T @ pair)
    return compress(mpo, cap, normalize=False)


def pilot_start(mpo):
    """Retain two disjoint adjacent pairs, maximizing their marginal trace norm."""
    n = len(mpo)
    trace = [w[:, 0] + w[:, 3] for w in mpo]
    left = [np.ones(1)]
    right = [None] * n + [np.ones(1)]
    for t in trace:
        left.append(left[-1] @ t)
    for i in reversed(range(n)):
        right[i] = trace[i] @ right[i + 1]

    # Each two-site window has a pair of four-dimensional physical legs.
    windows = []
    for a, b in zip(mpo, mpo[1:]):
        pair = a.reshape(-1, a.shape[-1]) @ b.reshape(len(b), -1)
        pair = pair.reshape(len(a), 2, 2, 2, 2, -1).transpose(0, 1, 3, 2, 4, 5)
        windows.append(pair.reshape(len(a), 16, -1))
    best = -1.0
    for i in range(n - 7):
        block = (left[i] @ windows[i].reshape(len(left[i]), -1)).reshape(16, -1)
        for j in range(i + 2, n - 5):
            z = block @ (windows[j] @ right[j + 2])
            z = z.reshape(4, 4, 4, 4).transpose(0, 2, 1, 3).reshape(16, 16)
            score = np.abs(la.eigvalsh((z + z.T) * 0.5)).sum()
            if score > best:
                best = score
                keep = (i, i + 1, j, j + 1)
            block = block @ trace[j]

    # Order the incoming wire first. Emit it unless it belongs to a chosen pair.
    gates = []
    memory = list(range(4))
    for j in range(4, n - 4):
        incoming = [j] + memory
        emit = next(i for i, site in enumerate(incoming) if site not in keep)
        order = [emit] + [i for i in range(5) if i != emit]
        perm = np.eye(32).reshape(2, 2, 2, 2, 2, 32).transpose(order + [5])
        gates.append(perm.reshape(32, 32))
        memory = [incoming[i] for i in order[1:]]
    return gates, keep


def lift(gates):
    """Embed each gate in the next memory width with one spectator qubit."""
    result = []
    for i, gate in enumerate(gates):
        r = len(gate) // 2
        g = gate.reshape(2, r, 2, r)
        if i == 0:
            # The former first fresh qubit now ends the initial memory register.
            g = g.transpose(0, 1, 3, 2)
        bigger = np.einsum("eab,xy->exayb", g.reshape(2, r, 2*r), np.eye(2))
        result.append(bigger.reshape(4*r, 4*r))
    return result


def _prefix(mpo):
    block = np.ones((1, 1, 1))
    for a in mpo:
        r = block.shape[1]
        pair = block.reshape(-1, r*r).T @ a.reshape(len(a), -1)
        block = pair.reshape(r, r, 2, 2, -1).transpose(4, 0, 2, 1, 3).reshape(-1, 2*r, 2*r)
    return block


def _suffix(mpo):
    block = np.ones((1, 1, 1))
    for a in reversed(mpo):
        r = block.shape[-1]
        pair = a.reshape(-1, a.shape[-1]) @ block.reshape(a.shape[-1], -1)
        block = pair.reshape(len(a), 2, 2, r, r).transpose(0, 1, 3, 2, 4)
        block = block.reshape(len(a), 2*r, 2*r)
    return block


def _forward(prefix, sites, gates, suffix, *, cache_left=True):
    """Cache H blocks for one reverse sweep. The terminal order is (memory, suffix)."""
    block = prefix
    left = []
    r = prefix.shape[1]
    for site, gate in zip(sites, gates):
        pair = site.reshape(len(site), -1).T @ block.reshape(len(site), -1)
        h = pair.reshape(2, 2, -1, r, r).transpose(2, 0, 3, 1, 4).reshape(-1, 2*r, 2*r)
        if cache_left:
            left.append(h)
        g0, g1 = gate[:r], gate[r:]
        block = (g0 @ h) @ g0.T + (g1 @ h) @ g1.T
    d = suffix.shape[1]
    z = block.reshape(-1, r*r).astype(float).T @ suffix.reshape(-1, d*d)
    z = z.reshape(r, r, d, d).transpose(0, 2, 1, 3).reshape(r*d, r*d)
    return (z + z.T) * 0.5, left


def _readout(z, suffix):
    """Optimize W and pull it back through the untouched suffix."""
    eigs, basis = la.eigh(z, driver="evd")
    sign = (basis * np.where(eigs < 0, -1.0, 1.0)) @ basis.T
    d = suffix.shape[1]
    r = len(z) // d
    sign = sign.reshape(r, d, r, d).transpose(1, 3, 0, 2).reshape(d*d, r*r)
    return (suffix.reshape(-1, d*d) @ sign).reshape(-1, r, r).astype(np.float32)


def _pullback(right, gate, site):
    """Form G.T @ (I_2 ⊗ R) @ G and close the fresh legs with the MPO."""
    r = right.shape[1]
    g0, g1 = gate[:r], gate[r:]
    h = g0.T @ (right @ g0) + g1.T @ (right @ g1)
    h = h.reshape(-1, 2, r, 2, r).transpose(1, 3, 0, 2, 4)
    return (site.reshape(len(site), -1) @ h.reshape(-1, r*r)).reshape(-1, r, r)


def _gradient(right, left, gate):
    """Half-gradient g for a tied real gate, linear in its gate argument."""
    r = right.shape[1]
    return np.vstack([((right @ g) @ left.transpose(0, 2, 1)).sum(axis=0)
                      for g in (gate[:r], gate[r:])])


def _cayley(gradient, gate):
    """One unit Cayley step with a Moore–Penrose curvature preconditioner."""
    p = gradient @ gate.T
    s, basis = la.eigh((p + p.T) * 0.5, driver="evd")
    skew = basis.T @ (p - p.T) @ basis
    denom = np.abs(s)[None, :] + np.abs(s)[:, None]
    cutoff = np.finfo(float).eps * len(gate) * denom.max()
    omega = np.divide(skew, denom, where=denom > cutoff, out=np.zeros_like(skew))
    half = (omega - omega.T) * 0.25
    rotated = basis.T @ gate
    return basis @ (2 * la.solve(np.eye(len(gate)) - half, rotated) - rotated)


def _orthogonalize(gate):
    try:
        return la.polar(gate)[0]
    except la.LinAlgError:
        # Some LAPACK builds fail on a nearly degenerate singular spectrum.
        u, _, vt = la.svd(gate, lapack_driver="gesvd")
        return u @ vt


def fit_stage(mpo, gates, memory, count):
    """Train once at fixed k. Use single precision only for cached contractions."""
    if not gates:
        return []
    end = memory + len(gates)
    prefix = _prefix(mpo[:memory]).astype(np.float32)
    sites = [a.astype(np.float32) for a in mpo[memory:end]]
    suffix = _suffix(mpo[end:])
    for _ in range(count):
        cache = [gate.astype(np.float32) for gate in gates]
        z, left = _forward(prefix, sites, cache, suffix)
        right = _readout(z, suffix)
        for i in reversed(range(len(gates))):
            h = left.pop()
            grad = _gradient(right, h, cache[i]).astype(float)
            proposal = _cayley(grad, gates[i])
            delta = proposal - gates[i]
            # f is exactly quadratic in G while the terminal sign stays fixed.
            quadratic = _gradient(right, h, delta.astype(np.float32))
            gain = 2 * (delta * grad).sum() + (delta * quadratic).sum()
            if gain > 0:
                gates[i] = proposal
                cache[i] = proposal.astype(np.float32)
            if i:
                right = _pullback(right, cache[i], sites[i])
    return [_orthogonalize(g) for g in gates]


def training_score(mpo, gates, memory):
    end = memory + len(gates)
    z, _ = _forward(
        _prefix(mpo[:memory]), mpo[memory:end], gates, _suffix(mpo[end:]), cache_left=False
    )
    return float(np.abs(la.eigvalsh(z, driver="evd")).sum())
