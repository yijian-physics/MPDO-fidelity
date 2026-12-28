"""Small Ising exact inputs prepared before the timed part of the run."""
from base import DATA, np, la
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import eigsh


def as_mps(v, n):
    tensors = []
    for i in range(n - 1):
        u, s, w = la.svd(v.reshape(-1, 2 ** (n - 1 - i)), full_matrices=False)
        r = max(1, int(np.sum(s > 1e-14)))
        tensors.append(u[:, :r].copy().reshape(-1, 2, r))
        v = s[:r, None] * w[:r]
    tensors.append(v.reshape(-1, 2, 1))
    return tensors


def make(n):
    bits = np.arange(2 ** n)
    pc = np.bitwise_count(bits).astype(int)
    even = bits[pc % 2 == 0]
    m = len(even)
    h = diags(2 * pc[even] - n, dtype=float, format='csr')
    for j in range(n):
        ix = even ^ (1 << j) ^ (1 << ((j + 1) % n))
        h -= csr_matrix((np.ones(m), (np.arange(m), np.searchsorted(even, ix))), shape=(m, m))
    val, state = eigsh(h, k=2, which='SA', v0=np.random.default_rng(121).normal(size=m), tol=1e-14)
    inputs = {}
    for l, x in zip('xy', state.T):
        v = np.zeros(2 ** n)
        v[even] = x
        inputs.update({l + str(i): a for i, a in enumerate(as_mps(v, n))})
    np.savez(DATA / f'Z_{n}.npz', **inputs, theta=0.0)
    # Determine the nonzero signed spectrum by factoring the error kernel.
    ker = (1 - 2 * 0.15) ** pc[even[:, None] ^ even[None, :]]
    c = la.cholesky(ker, lower=True)
    x, y = state.T
    s = abs(la.eigvalsh(c.T @ ((x * y)[:, None] * c)))
    print(n, s.sum(), s.max(), np.linalg.norm(s))
    np.save(DATA / f'spectrum_{n}.npy', s)


if __name__ == '__main__':
    DATA.mkdir(exist_ok=True)
    for n in [4, 6, 8, 10]:
        make(n)
