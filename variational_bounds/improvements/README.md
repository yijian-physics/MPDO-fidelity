# Optional improvements

The two methods in this directory can be run independently. [Fixed blocks](FIXED_BLOCKS.md) give an independent lower bound by measuring the environment near the probes. The weighted upper bound below uses a symmetry of the XXZ input. Neither method changes the default algorithm in the [main note](../docs/MPDO_fidelity_simplified.pdf).

## Results with both options

[See the two noise strengths side by side in the talk](../docs/talk/README.md#7-when-the-xxz-intervals-separate).

For each row, the lower bound comes from a fresh two-window optimization. The upper bound comes from contracting a previously trained weighted MPO on the full input and refitting its scalar coefficients. Both columns use unsquared fidelity. These optional results leave the original [benchmark table](../benchmarks/) unchanged.

| Case | Two-window lower | Weighted upper | Historical interval |
|---|---:|---:|---|
| Q_64 | 0.275536 | 0.327503 | [0.278079, 0.327503] |
| Q_64_q20 | 0.333938 | 0.494281 | [0.333938, 0.494281] |
| T_64 | 0.383536 | 0.437078 | [0.383536, 0.437078] |

Run `python improvements/fixed_blocks.py Q_64` and `python improvements/weighted.py --replay Q_64` for the first row. Substitute either of the other case names to repeat the comparison for that input.

## Try the weighted upper bound

Run these commands from `variational_bounds/` after installing the package. Limiting BLAS to one thread reduces overhead in the many small matrix products.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python improvements/weighted.py
python -m unittest discover -s improvements -p 'test_weighted.py'
```

The first command in Python trains a bond-4 matrix product operator (MPO) on the 24-site example. It demonstrates the local solver. For a numerical comparison, the following commands independently contract the three trained witnesses at the full stored input bond dimension. Allow several minutes and a few GB of free memory for the largest run.

```sh
python improvements/weighted.py --replay Q_64
python improvements/weighted.py --replay Q_64_q20
python improvements/weighted.py --replay T_64
```

| Case | $\Delta$ | $q$ | Stored MPO bond | Simplified upper | Weighted upper |
|---|---:|---:|---:|---:|---:|
| Q_64 | 0.5 | 0.1 | 52 | 0.342760 | 0.327503 |
| Q_64_q20 | 0.5 | 0.2 | 26 plus reflection | 0.503739 | 0.494281 |
| T_64 | 0.8 | 0.1 | 20 plus reflection | 0.440587 | 0.437078 |

Here $\Delta$ is the XXZ anisotropy and $q$ is the probability of a two-spin Pauli $XX$ error on each bond. The bounds refer to the normalized dual matrix product states (MPS) in the package. They do not cover errors in the original ground-state calculation or dual transformation. Floating-point roundoff is not enclosed. The comparison uses different training budgets. Take the smaller of the generic and weighted upper bounds when both were evaluated on the same input.

## Why the correction works

Let $B$ be the normalized purification viewed as a matrix with physical row and noise-history column. In the XXZ dual basis, $Y=OB$ with $O$ a product of Pauli $Z$ operators on the central half of the chain. Since $O=O^\dagger$, the overlap $M=B^\dagger Y$ is Hermitian. We use root fidelity $F=\lVert M\rVert_1$, where the trace norm sums singular values.

Take any anti-Hermitian operator $K$ and positive definite metric $H$ on the physical spins. The Hermitian part of $B^\dagger(Y-KB)$ equals $M$. The triangle inequality and invariance under adjoints bound its trace norm by that of $B^\dagger(Y-KB)$. Inserting $H^{1/2}H^{-1/2}$ and applying the Schatten Cauchy–Schwarz inequality gives

$$
F^2\leq \operatorname{Tr}(B^\dagger HB)\,
\operatorname{Tr}\big[(Y-KB)^\dagger H^{-1}(Y-KB)\big].
$$

For a general pair of inputs the Hermiticity condition may fail. The code checks the central sign string site by site in the supplied MPS gauge. For other pairs use the generic product bound.

### Positive metric and tensor contractions

With $X_i,Z_i$ the Pauli matrices on site $i$ and $h_i,g_i$ real fields, set

$$
D=\exp\left(\tfrac12\sum_i h_i Z_i\right),\qquad
G=\exp\left(\sum_{i=1}^{N-2}g_i X_{i-1} Z_i X_{i+1}\right),\qquad H=DGD.
$$

Indices start at zero. The three-site operators commute and square to the identity $I$. Each exponential expands into a choice between $I\cosh g_i$ and $X_{i-1}Z_iX_{i+1}\sinh g_i$. The two binary choices crossing a cut form the virtual index of an MPO with bond at most four. The routine `_paths` builds that MPO. Negating the fields gives its inverse. The diagonal $D$ acts directly on the physical leg of each input tensor.

Write $a=\lVert DB\rVert_F$, $c=\lVert D^{-1}Y\rVert_F$, where $\lVert\cdot\rVert_F$ is the Frobenius norm. Define $A=DB/a$, $C=D^{-1}Y/c$ and $K=(c/a)DWD$ for a real skew-symmetric MPO $W$. These letters refer only to the weighted construction. Its bound becomes

$$
U^2=(ac)^2\operatorname{Tr}(A^\dagger G A)\,\langle C-WA,C-WA\rangle_-,
\qquad \langle S,T\rangle_- = \operatorname{Tr}(S^\dagger G^{-1}T).
$$

The transfer routine `_push` traces the noise legs with the two-by-two matrix `env @ env.T`. It advances two input MPS bonds and up to two MPO bonds for each active metric index. The full contraction never forms the dense operators.

### Sweeps and final scalar fit

The routine `fit` expands each local core in $I,Z,X,ZX$. The coefficient tensor has axes (left bond, basis index, right bond). Two binary labels on each bond count the parity of transpositions and spin flips. Allowed coefficients carry the labels forward by addition modulo two. The boundary conditions enforce an odd number of skew factors $ZX$ and an even number of spin flips in every surviving string. Therefore $W^T=-W$.

At fixed metric and fixed neighboring tensors, the squared weighted residual is a quadratic function of the allowed coefficients on one site. The solver contracts its normal equations from the left and right environments, uses a least-squares solve and moves the orthogonality center by a QR decomposition in each sector. The dense local solve is intended for modest bond dimensions. The fixed metric in `fields` reproduces the profile of Q_64. Supply `metric=(h, g)` to use other fields with zero endpoint entries in $g$.

The routine `score` fits $W=\sum_j z_j W_j$ to the full input. The first direction is the trained MPO. With `reflection=True` a second direction reverses the sites and exchanges the two virtual legs. No reflection invariance of the state is required. With $P_{ij}=\langle W_i A,W_j A\rangle_-$ and $l_i=\langle W_i A,C\rangle_-$, solve $Pz=l$ by least squares. Evaluate the residual as $\langle C,C\rangle_- - 2l^Tz + z^TPz$.

```python
from mpdo_bounds import load_case
from improvements.weighted import fit, load_witness, score

x, y, env, _ = load_case("Q_24")
w = fit(x, y, env, bond=4, sweeps=4)
print(score(x, y, env, w, reflection=True).upper)

x, y, env, _ = load_case("Q_64")
print(score(x, y, env, load_witness("Q_64")).upper)
```

### What replay verifies

Each NPZ contains only the two real metric profiles and the packed MPO tensors (allowed Pauli coefficients, bond sizes and charge labels). The replay command recomputes all moments and compares the resulting bound with the reference to $10^{-9}$. The eight-site test independently constructs dense purifications, the metric and its inverse action. It checks both variants against direct matrix algebra and the exact trace norm.

The historical training used additional warm starts. For Q_64 two rank-26 directions were combined into a direct sum, followed by ten sweeps on the virtual bonds and two on the full tensors using an input MPS capped at 26. The two supplementary witnesses were trained with adapted fields and a reflected direction held fixed during each sweep. The portable solver implements the fixed-metric one-site fit. Replaying each stored witness verifies the final upper bound without retraining the historical initialization and field schedules.
