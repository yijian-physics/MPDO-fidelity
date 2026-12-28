"""Real MPO contractions used in the product-plus-residual bound.

A norm environment stores two copies of each virtual bond. The first pair
is fused, so its shape is (c*c, a, a). Exchanging both copies leaves the
environment invariant. All arithmetic is double precision except for the
packed cache used on the far side of a training sweep.
"""

from math import isqrt

import numpy as np


def mpo(site):
    """Split the four-dimensional physical index into (row, column)."""
    return site.reshape(len(site), 2, 2, site.shape[-1])


def transpose(site):
    return site.swapaxes(1, 2)


def reverse(site):
    return site.transpose(2, 1, 0).copy()


def interchange(env, c):
    """Exchange the A and C bond pairs when opening a C site."""
    a = env.shape[-1]
    return env.reshape(c, c, a, a).transpose(2, 3, 0, 1).reshape(a * a, c, c)


def _pairs(left, site):
    """Contract both copies of a fixed site into the left environment.

    With L[u,v,a,b] and G[u,i,q,k], form
    F[k,l,a,i,b,j] = sum_{u,v,q} L[u,v,a,b] G[u,i,q,k] G[v,j,q,l].
    Yield one triangular row (l >= k) at a time. Blocking k avoids
    materializing the full intermediate when scoring the original MPS.
    """
    c, _, _, d = site.shape
    a = left.shape[-1]
    g = np.ascontiguousarray(site.transpose(3, 1, 2, 0))
    left = left.reshape(c, -1)
    for start in range(0, d, 16):
        partial = g[start:start + 16].reshape(-1, c) @ left
        for k, row in enumerate(partial.reshape(-1, 2, 2 * c, a * a), start):
            block = g[k:].reshape(-1, 2 * c) @ row
            yield k, block.reshape(2, d - k, 2, a, a)


def _store_pair(out, k, row):
    """Fill a triangular row and its block transpose."""
    row[0] = (row[0] + row[0].T) * 0.5
    out[k, k:] = row
    out[k + 1:, k] = row[1:].swapaxes(1, 2)


def _norm_step(left, variable, fixed):
    """Close one site of ||variable.T @ fixed||_F^2."""
    a, _, _, b = variable.shape
    d = fixed.shape[-1]
    out = np.empty((d, d, b, b))
    z = variable.transpose(1, 0, 2, 3).reshape(2 * a, 2 * b)
    for k, block in _pairs(left, fixed):
        # Contract i,a (in that order) and trace the other physical index.
        f = block.transpose(1, 0, 3, 2, 4).reshape(-1, 2 * a, 2 * a)
        temp = f @ z
        row = z[:, :b].T @ temp[:, :, :b] + z[:, b:].T @ temp[:, :, b:]
        _store_pair(out, k, row)
    return out.reshape(d * d, b, b)


class Gram:
    """Matrix-free local norm action and its diagonal (Fig. 5 of the note)."""

    def __init__(self, left, right, fixed):
        d = fixed.shape[-1]
        h = 2 * left.shape[-1]
        f = np.empty((d, d, h, h))
        for k, block in _pairs(left, fixed):
            row = block.transpose(1, 3, 0, 4, 2).reshape(-1, h, h)
            _store_pair(f, k, row)
        self.left = f.reshape(d * d, h, h)
        self.right = np.ascontiguousarray(right)
        # The remaining physical index is an identity factor.
        diag = self.left.diagonal(axis1=1, axis2=2).T @ self.right.diagonal(
            axis1=1, axis2=2
        )
        self.diag = diag.reshape(h // 2, 2, 1, -1)

    def __call__(self, z):
        # Sum F[k,l] @ z @ R[k,l].T with a spectator physical index.
        # Bound the temporary size independently of the number of bond pairs.
        h, b = self.left.shape[-1], z.shape[-1]
        x = z.reshape(h, 2 * b)
        result = np.zeros((2 * h, b))
        for start in range(0, len(self.left), 64):
            section = slice(start, start + 64)
            temp = self.left[section].reshape(-1, h) @ x
            result += (temp.reshape(-1, 2 * h, b) @
                       self.right[section].swapaxes(1, 2)).sum(axis=0)
        return result.reshape(z.shape)


def boundary():
    """Empty environments for n1, n3 and g0 in Fig. 4b."""
    return tuple(np.ones((1, 1, 1)) for _ in range(3))


def advance(env, sites, forward):
    """Advance the three nontrivial environments by one site."""
    if not forward:
        sites = map(reverse, sites)
    x, y, a, c = map(mpo, sites)
    ab = _norm_step(env[0], transpose(a), x)
    ac = _norm_step(env[1], a, c)
    cross = np.einsum(
        'abc,aijd,ciue,bjuf->dfe', env[2], a, c, y,
        optimize=['einsum_path', (0, 1), (0, 2), (0, 1)],
    )
    return ab, ac, cross


def linear(left, right, y, fixed, *, open_a):
    """Open A or C in g0, leaving a four-leg tensor."""
    equation = 'abc,bjue,def,ciuf->aijd' if open_a else 'abc,bjue,def,aijd->ciuf'
    return np.einsum(
        equation, left, y, right, fixed,
        optimize=['einsum_path', (0, 3), (0, 2), (0, 1)],
    )


def _pack_pair(tensor):
    c = isqrt(len(tensor))
    a = tensor.shape[-1]
    packed = np.empty((c * (c + 1) // 2, a, a), dtype=np.float32)
    offset = 0
    for i, row in enumerate(tensor.reshape(c, c, a, a)):
        packed[offset:offset + c - i] = row[i:]
        offset += c - i
    return c, packed


def _unpack_pair(cache):
    c, packed = cache
    a = packed.shape[-1]
    out = np.empty((c, c, a, a))
    offset = 0
    for i in range(c):
        out[i, i:] = packed[offset:offset + c - i]
        out[i + 1:, i] = out[i, i + 1:].swapaxes(1, 2)
        offset += c - i
    return out.reshape(c * c, a, a)


def pack(env):
    return _pack_pair(env[0]), _pack_pair(env[1]), env[2].astype(np.float32)


def unpack(cache):
    return _unpack_pair(cache[0]), _unpack_pair(cache[1]), cache[2].astype(float)
