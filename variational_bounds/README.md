# Variational bounds on MPDO fidelity

Compute a lower and an upper bound on the **unsquared Uhlmann fidelity** of two matrix product density operators (MPDOs). The implementation accepts real, normalized qubit matrix product states (MPS) in a shared dephasing basis. It includes the Ising conformal field theory code and XXZ strong-to-weak spontaneous symmetry breaking (SWSSB) examples.

[Markdown talk](docs/talk/README.md) · [Illustrated algorithm note](docs/MPDO_fidelity_simplified.pdf) · [LaTeX source](docs/MPDO_fidelity_simplified.tex) · [Benchmarks](benchmarks/) · [Optional XXZ methods](improvements/)

## Run an example

Use Python 3.10 or later, NumPy and SciPy. From the repository root, run

```sh
cd variational_bounds
python -m pip install .
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m mpdo_bounds X_24
```

The last command trains both bounds with a small budget and prints a JSON record. Read `lower` and `upper` for the final interval. The quick example gives approximately **[0.612, 0.950]**. To use the larger training schedule in the note, add `--full`. For a source checkout with dependencies already available, setting `PYTHONPATH=src` also works. No C++ compiler, Julia installation or data download is required.

## Use the Python API

```python
from mpdo_bounds import load_case, lower_bound, upper_bound

x, y, env, theta = load_case("X_24")
lo = lower_bound(x, y, env, theta=theta, memory=2, sweeps=(3, 2),
                 b_train=4, b_eval=(4, 5), chi=6, cap=8)
hi = upper_bound(x, y, env, theta=theta, stages=((4, 4, 6, 2),))
print(lo.value, hi.value)
print(lo.b_eval, lo.orthogonality_error)
print(hi.history[hi.stage - 1])
```

For your own states, supply two lists of real arrays in `(left bond, spin, right bond)` order with open ends. Each spin dimension must equal two. Both MPS must have unit norm. The bond dimensions of the two lists may differ. Use `env = dephasing(p)` from `mpdo_bounds` for independent phase flips of probability $p$ in this basis. Row 0 corresponds to the $+1$ eigenvalue and row 1 to $-1$. A basis change can turn a different Pauli noise axis into this form.

If $x(s)$ and $y(s)$ are amplitudes of spin string $s$, define $B_{s,e}=x(s)\prod_i \mathrm{env}_{s_i,e_i}$ and $Y_{s,e}=y(s)\prod_i \mathrm{env}_{s_i,e_i}$, where $e$ labels error histories. The output brackets $F=\lVert B^\dagger Y\rVert_1$, the sum of the singular values of the cross matrix. The derivations in the note start from general purifications. The real dephasing implementation exploits the symmetry of this cross matrix and does not accept arbitrary complex MPDO tensors.

### Lower bound

[The circuit solver](src/mpdo_bounds/lower.py) makes a single sequential pass and its adjoint around a terminal unitary. Each forward gate acts on the memory and one fresh qubit, then emits one qubit. The terminal unitary is optimized by a matrix sign. Training alternates a forward contraction with a backward sweep of preconditioned Cayley proposals. See [the training code](src/mpdo_bounds/_lower_train.py) and pages 1–4 of the note.

- `memory` is the initial number of memory qubits. Each entry of `sweeps` trains at the next width, starting at `memory`.
- `b_train` and `b_eval` count terminal qubits. The last memory width must be at most `b_train`, and every evaluation width must be between `b_train` and the chain length. The default schedule needs at least 11 sites. The terminal matrix has size $2^b\times 2^b$.
- `chi` and `cap` limit the training MPS and cross-MPO bonds. The final contraction uses the original inputs. To rescore the chosen prefix with the optimal terminal unitary, use `score_circuit(x, y, env, lo.gates, lo.memory)` from `mpdo_bounds`.

### Upper bound

[The product solver](src/mpdo_bounds/upper.py) optimizes independent matrix product operators (MPOs) $A,C$. Its objective is

$$
U=\lVert AB\rVert_F\lVert C\rVert_F + \lVert Y-A^\dagger C\rVert_F.
$$

The subscript $F$ denotes the Frobenius norm. The [contraction routines](src/mpdo_bounds/_upper_contractions.py) apply the local Gram matrices without assembling the full matrix. Each visit takes a preconditioned conjugate-gradient direction and an analytic step on the tangent quadratic. Pages 5–7 derive the update.

- Each stage is `(A bond cap, C bond cap, first input MPS cap, one-way passes)`. Later stages reuse the previous factors.
- `hi.A` and `hi.C` are the selected four-leg MPO tensors in `(left, row, column, right)` order. The optimal final scalar is already included in `hi.C`.
- `hi.history` reports the product, residual, training value and forward/reverse disagreement at each stage.

### Reading the result

`.raw` is the full-input bound. `.value` applies a supplied allowance `theta` in radians for the sum of the two state errors in fidelity angle. Its default is zero. Training scores on compressed inputs are diagnostics only. The mathematical inequalities hold in exact arithmetic. These numerical results use floating point without interval enclosures.

## Verification and extensions

The [matched CPU comparison](benchmarks/lee_moon/) reports Ising Z results at 10, 24 and 128 sites, with an independent implementation of the Lee–Moon trace-norm algorithm.

```sh
python -m unittest discover -s tests -v
python -m unittest discover -s improvements -v
python benchmarks/compare.py
```

The tests include dense checks of both tensor networks, the local Gram action, orthogonality, angle corrections, input normalization and the optional methods. The comparison script reads the archived benchmark table. See [running all cases](benchmarks/README.md) for fresh training.

The [improvements directory](improvements/) contains independent XXZ measurements and a weighted upper bound with three trained MPO witnesses. The default solver never imports them. The installed Python package includes the core code and the input tensors. The source distribution and this checkout also include the note, comparison scripts, tests and optional methods.
