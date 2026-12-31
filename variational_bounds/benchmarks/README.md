# Reproducing the benchmarks

The [talk](../docs/talk/README.md#4-training-and-scoring) shows how the training stages change the interval and interprets the [Ising](../docs/talk/README.md#5-ising-codewords) and [XXZ](../docs/talk/README.md#6-the-xxz-fidelity-correlator) results.

The [archived table](MPDO_fidelity_benchmarks.csv) gives unsquared fidelity bounds with the original Ising input error allowances. It is the source of Table 1 on page 9 of the [algorithm note](../docs/MPDO_fidelity_simplified.pdf). The [case loader](../src/mpdo_bounds/common.py) reads the included input tensors. The solver never uses reference endpoints during training.

For the separate Ising Z comparison at matched CPU budgets, see the [Lee–Moon benchmark](lee_moon/) and its [report](lee_moon/Ising_Z_benchmark.pdf).

## Commands

From `variational_bounds/` with the package installed, inspect the archived comparisons or train a case.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python benchmarks/compare.py
mkdir -p runs
python -m mpdo_bounds X_24 --full > runs/X_24.jsonl
python benchmarks/compare.py runs/X_24.jsonl
```

To rerun all eight cases, use the following commands. The full schedule can be expensive on a laptop. Each line is written after completing one case.

```sh
python -m mpdo_bounds all --full > runs/all.jsonl
python benchmarks/compare.py runs/all.jsonl
```

For a single endpoint, use `python -m mpdo_bounds Q_64 --full --side lower` or `--side upper`. The comparison script expects a two-sided run. Omitting `--full` selects a low-cost installation check. Only the full schedule targets the accuracy in the table.

## Inputs and archived results

A case passes when each endpoint loses less than 0.01 against its best historical reference. Loss is the positive part of reference minus new for the lower bound and new minus reference for the upper bound. Improvements carry zero loss. The criterion measures endpoint quality, independently of interval width.

| Case | Physical model | N | Error probability | Historical interval | Simplified interval | Decision |
|---|---|---:|---:|---|---|---|
| Z_24 | Ising Z | 24 | 0.15 | [0.454080, 0.475316] | [0.448246, 0.480314] | Pass |
| Z_64 | Ising Z | 64 | 0.15 | [0.283207, 0.326553] | [0.274169, 0.335995] | Pass |
| X_24 | Ising X | 24 | 0.15 | [0.747400, 0.765815] | [0.747730, 0.764455] | Pass |
| X_64 | Ising X | 64 | 0.15 | [0.776062, 0.804568] | [0.772752, 0.807170] | Pass |
| Q_24 | XXZ A, Δ = 0.5 | 24 | 0.10 | [0.397039, 0.453519] | [0.399116, 0.451911] | Pass |
| Q_64 | XXZ A, Δ = 0.5 | 64 | 0.10 | [0.278079, 0.327503] | [0.272747, 0.342760] | Upper misses |
| Q_64_q20 | XXZ B, Δ = 0.5 | 64 | 0.20 | [0.333938, 0.494281] | [0.307692, 0.503739] | Lower misses |
| T_64 | XXZ C, Δ = 0.8 | 64 | 0.10 | [0.383536, 0.437078] | [0.382155, 0.440587] | Pass |

The first six cases are the primary set. The last two are supplementary stress tests. The [optional improvements](../improvements/) address both misses and are excluded from the simplified results.

**Ising.** The two MPS are the lowest two even-parity states of the periodic critical Ising chain in the eigenbasis of the Pauli noise operator. Each site undergoes that Pauli error independently. The supplied sum of the two fidelity-angle error allowances is stored as `theta` in each archive.

**XXZ.** The periodic zero-magnetization state uses the Hamiltonian and sign convention on page 8. The noise probability is the actual probability of an XX error on each bond. In the dual basis one spin labels the product of two adjacent Pauli X eigenvalues. Applying the probe at sites N/4 and 3N/4 multiplies the second MPS by a diagonal sign on the half-open interval [N/4, 3N/4), counting from zero. The two Q_64 cases share the same MPS. The input bond cap is 80. The reported bounds apply to these normalized dual MPS. Ground-state preparation and dual compression errors are outside this comparison.

## Resource schedules

The first circuit fit uses memory widths 4, 5 and 6 with 48, 24 and 16 reverse sweeps, training terminal width 8, input cap 18 and cross cap 36. Every fit is rescored at terminal widths 10 and 11. For each 64-site XXZ case, both fits start from the four-site pilot. The additional fit uses 72, 36 and 24 sweeps, training terminal width 9 and caps 22 and 52. The larger fully rescored lower bound wins.

| Upper stage | A cap | C cap | First input cap | One-way passes | Cases |
|---|---:|---:|---:|---:|---|
| 1 | 8 | 10 | 10 | 6 | All |
| 2 | 16 | 14 | 12 | 6 | All |
| 3 | 24 | 20 | 16 | 6 | All |
| 4 | 32 | 26 | 20 | 6 | All |
| 5 | 36 | 30 | 22 | 4 | Z_64, Q_64, T_64 |
| 6 | 36 | 30 | 22 | 2 | Z_64, Q_64 |

The initial C uses half of the unnormalized rank-8 approximation to the second state, lifted with its noise leg. Each tensor visit uses at most nine PCG iterations and a relative tolerance of 1e−6. The smallest fully rescored upper bound wins. The schedules vary across cases, so the table compares accuracy across unequal compute budgets.

## Reproducibility

The portable solver uses NumPy and SciPy for the contractions. The original upper-bound runs used compiled kernels with a different summation order. Nonconvex training, SVD conventions and rounding in the single-precision sweep caches can change the resulting tensors. The final contractions are double precision. No rigorous floating-point enclosure is claimed.

On Python 3.12.16, NumPy 2.3.5 and SciPy 1.17.0 with one BLAS thread, the three 24-site full schedules gave the following results. All three lower bounds agreed with the archived values at the displayed precision.

| Case | Packaged lower | Packaged upper | Archived upper | Absolute upper difference |
|---|---:|---:|---:|---:|
| Z_24 | 0.44824619 | 0.48037445 | 0.48031422 | 0.00006023 |
| X_24 | 0.74772964 | 0.76443052 | 0.76445463 | 0.00002410 |
| Q_24 | 0.39911554 | 0.45191129 | 0.45191135 | 0.00000006 |

In the CSV, `L_reference` and `U_reference` are the archived historical endpoints. The source filenames and column names record their provenance. `L_new` and `U_new` are the archived simplified results. `L_raw` and `U_raw` precede the input angle corrections. The remaining columns record training dimensions, scores by stage, and numerical diagnostics. Use unrounded values when testing the tolerance.
