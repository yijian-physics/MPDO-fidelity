# Ising fidelity under a matched CPU budget

[Talk on the matched comparison](../../docs/talk/README.md#8-a-matched-cpu-budget) · [Three-page report](Ising_Z_benchmark.pdf) · [Results table](Ising_Z_matched.csv) · [LaTeX source](Ising_Z_benchmark.tex) · [Numerical checks](verify.py)

How accurately can the two solvers estimate **unsquared Uhlmann fidelity** before a single CPU budget expires? We compare the [Liu–Zou (LZ) solver](../../src/mpdo_bounds/) with [our independent implementation](lm.py) of the Lee–Moon (LM) trace-norm algorithm. The test uses the two lowest even-parity states of the periodic critical Ising chain $H=-\sum_i(X_i X_{i+1}+Z_i)$. Each site undergoes a $Z$ error independently with probability $0.15$.

| Sites | LZ interval | LM estimate at cutoff | CPU seconds, LZ / LM | LM poles above tolerance |
|---:|---:|---:|---:|---:|
| 10 | [0.60653, 0.61238] | 0.596262 | 33.2 / 31.6 | 17/18 |
| 24 | [0.44828, 0.48034] | 0.399450 | 171.0 / 166.1 | 24/26 |
| 128 | [0.16458, 0.35241] | 0.023247 | 152.6 / 146.9 | 29/30 |

Intervals were rounded outwards. They refer to the common normalized input MPS. The table reports one pair of runs per size. The LZ schedule varies between sizes, so times are comparable within each row. At 128 sites, including the supplied state errors widens the interval to [0.16329, 0.35364]. Floating-point roundoff is not enclosed.

**What the numbers establish.** Given $L\le F\le U$, the absolute error of the midpoint is at most $(U-L)/2$. For an estimate $f<L$, its error is at least $L-f$. At 128 sites, the first error is at most 0.09392 and the second at least 0.14133. The 10-site exact value is 0.60975360. The absolute errors there are 0.000298 and 0.013491, respectively.

**Scope.** The LM estimates are unconverged. They quantify the accuracy achieved by this implementation within the measured CPU limits. A fully converged LM result at 128 sites is unknown. Compression, spectral normalization, and the rank and sweep schedules all affect this comparison. Page 2 of the report bounds the exact rational target on the *same compressed operator* to isolate part of the optimization error.

## Run the comparison

Run the following from the repository root on Linux. The scripts import the sibling `src/mpdo_bounds` package directly. Tested with Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0 and mpmath 1.3.0.

```sh
cd variational_bounds/benchmarks/lee_moon
python3 -m pip install -r requirements.txt
python3 prep.py
python3 verify.py
python3 run.py 10 24 128
```

[prep.py](prep.py) diagonalizes the even sector for 4, 6, 8 and 10 sites and writes the MPS and reference singular values under `data/`. [verify.py](verify.py) checks the matrix construction, Zolotarev coefficients, one-site linear system, full-rank resolvents and projected trace norm against dense calculations. The 24-site pair comes from the existing [Z_24 case](../../src/mpdo_bounds/data/Z_24.npz). To run only 10 sites, use `python3 run.py 10`. The driver prepares the small inputs automatically.

Each invocation of [run.py](run.py) creates a fresh directory under `runs/`. It writes the two JSON-lines logs for each size, `matched.csv` and `pole_details.csv`. [summarize.py](summarize.py) reconstructs the estimate from the best completed objective at each shift and verifies the CPU cutoff. Pass it a run directory to rebuild both tables. The archived results table above stays unchanged.

### Replay a fixed amount of work

To remove variation in how many updates fit the deadline, use the following after preparing the inputs.

    python3 paired.py 10 --replay | tail -1
    python3 paired.py 24 --replay | tail -1

This mode recomputes the first 58, 84 and 68 LM updates for 10, 24 and 128 sites, respectively. It uses the work counts only, without loading any reference estimate. Its final record has phase `replay_finish` and is excluded from the timed comparison. On a fresh 10-site check, the time limit admitted 61 updates (0.599231). The estimate after the original 58 updates was unchanged (0.596262).

### 128 sites

The original 128-site inputs are included in the repository. [hi_128_0.npz](data/hi_128_0.npz) contains the lowest even-parity state and [hi_128_1.npz](data/hi_128_1.npz) contains the next even-parity state. The loader reads both directly from `data/`. Leave `ISING_128_DIR` unset to use the included pair.

To check the files against the [original checksums](SHA256SUMS) and run just this size, use the following commands from this directory after installing the dependencies.

```sh
sha256sum -c SHA256SUMS
python3 run.py 128
```

For the published Lee–Moon estimate, replay the 68 accepted updates. The expected result is approximately `0.023246885`. The timed command above can stop at a different update.

```sh
python3 paired.py 128 --replay | tail -1
```

Each NPZ holds one normalized real MPS in the $Z$ eigenbasis. Tensor `arr_i` has shape (left bond, 2, right bond) for sites 0 through 127. Index 0 on the physical leg has eigenvalue +1. The scalar `err` bounds the state-vector norm error. The combined angle allowance is $\sum_j 2\arcsin(\mathrm{err}_j/2)$. The reported pair has maximum MPS bonds 64 and 128. Replacing either state changes the numerical experiment.

## Timing and approximations

- [paired.py](paired.py) lists all settings. Two fresh processes run sequentially on one logical CPU with one BLAS thread and a 4 GiB address-space limit each. Use `--cpu 4` to select a permitted CPU. The archived runs used CPU 4 for 128 and CPU 6 for 10 and 24 on an AMD EPYC 9V74. The host also ran independent jobs on other CPUs.
- The LZ schedule sets the CPU allowance. Timers exclude imports, input generation, loading and validation. The runs pay for operator construction, coefficient generation, optimization and rescoring. LZ evaluates both endpoints on the full inputs. There are no fitted starting tensors from earlier benchmarks.
- The LM run retains the latest complete update within the allowance. The last trial can finish after the cutoff. Its time appears in `LM_cpu_with_discarded_s` and its result is discarded. Hardware, BLAS and load can change the last accepted update. A time-limited rerun may therefore change the estimate.
- At 128 sites the exact product bond can reach 8192. [cross.py](cross.py) builds a symmetric cross MPO with cap 12 by a truncated contraction followed by two projection sweeps. The [LM solver](lm.py) scales by its Frobenius norm and restores that factor in the answer. At 10 sites the cross matrix is retained to numerical precision.
- We solve shifts in descending order, then increase the solution bond, refining the largest contributions first. The relative change threshold is $10^{-6}$, checked after each return sweep. Time and sweep limits may interrupt convergence. Local Cholesky solves and a separate full contraction check the objective.

## Additional checks

The following runs are outside the paired budgets. Use the same 128-site input directory as above. The [projected calculation](audit_cut.py) at $D=12$, $\ell=10^{-12}$ and $r=30$ gives a lower bound of 0.06785 on the exact rational target. This exceeds the timed value by at least 0.04460. The [low-bond control](control.py) first rounds both states to bond four and keeps all 16 cross channels. It concerns a different state pair.

```sh
python3 audit_cut.py quick 12 10
python3 ladder.py 128 12 1e-12 30 6,12 12,12 16,10
python3 ladder.py 128 10 1e-18 34 4,20 8,20 12,16
python3 control.py
python3 extended_lz.py lower
python3 extended_lz.py upper
```

Each argument after the pole count in [ladder.py](ladder.py) gives the solution bond and maximum number of one-way sweeps per pole. To rebuild the PDF, run `pdflatex -halt-on-error Ising_Z_benchmark.tex` with Latin Modern, amsmath, amssymb, booktabs, geometry, graphicx and xcolor installed. The figure is included. To regenerate it from the archived table, install ReportLab and run `python3 plot.py`.

## References

- Y. Liu and Y. Zou, [Polynomial-time certification of fidelity for many-body mixed states and mixed-state universality classes](https://arxiv.org/abs/2601.13333v1), Fig. 3. The [current solver](../../docs/MPDO_fidelity_simplified.pdf) includes the independent-factor upper bound.
- S. Lee and E.-G. Moon, [Tensor-Network Algorithm for Many-Body Trace Norms](https://arxiv.org/abs/2606.11882v1), Eqs. (1)–(7) and Appendix A. Their Eq. (10) uses squared fidelity. This report uses the trace norm before squaring throughout.
