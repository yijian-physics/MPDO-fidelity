# Tighter bounds on MPDO fidelity

**How much accuracy do we lose by bounding fidelity through trace distance?** Take the two lowest even-parity states of a ten-site critical Ising ring. Apply a Pauli $Z$ error independently at each site with probability $0.15$.

![Upper bounds on a common scale. The trace-distance formula gives 0.66135 and the direct fit gives 0.61238. The exact root fidelity is 0.60975.](figures/ten-sites.svg)

Even with **exact** trace distance, the [original upper bound](https://arxiv.org/pdf/2601.13333#page=3) sits $0.05159$ above the fidelity. A direct fit with two matrix product operators (MPOs) brings that gap down to $0.00262$. On this pair, that is a **19.7-fold reduction in the excess**.

The new lower and upper bounds together give **[0.60653, 0.61238]**. Exact diagonalization gives **0.60975360**.

<details>
<summary>Check the comparison on ten sites</summary>

In [our original paper, Eqs. (4)–(5)](https://arxiv.org/pdf/2601.13333#page=3), a circuit gives a lower bound $t$ on trace distance $T=\tfrac12\lVert\rho-\sigma\rVert_1$. The resulting upper bound satisfies

$$
\sqrt{1-t^2}\ \ge\ \sqrt{1-T^2}\ \ge\ F.
$$

Dense diagonalization gives $T=0.750079190$. This gives $0.661348024$ for the middle expression, the tightest possible result from that inequality for this pair. The [archived direct fit](../../benchmarks/lee_moon/Ising_Z_matched.csv) gives $0.612378341$. The ratio uses the unrounded differences from $F$. It compares upper bounds on one input, with no claim about runtime.

From the repository root, run the [dense calculation](ten_sites.py) with NumPy. The last two commands regenerate the small inputs and fit both endpoints with the [ten-site schedule](../../benchmarks/lee_moon/paired.py#L21-L27).

```sh
python3 variational_bounds/docs/talk/ten_sites.py
cd variational_bounds/benchmarks/lee_moon
python3 prep.py
python3 paired.py 10
```

</details>

**Method** [One overlap](#1-one-overlap-gives-both-bounds) → [Lower](#2-lower-bound) → [Upper](#3-upper-bound) → [Optimization](#4-training-and-scoring)  
**Applications** [Ising](#5-ising-codewords) · [XXZ](#6-the-xxz-fidelity-correlator) · [Refinements](#7-when-the-xxz-intervals-separate) · [128 sites](#8-a-matched-cpu-budget) · [Follow-up](#9-what-is-missing)

---

## 1. One overlap gives both bounds

Write the purifications as matrices $B,Y$ with physical rows $s$ and environment columns $e$. Then $\rho=BB^\dagger$, $\sigma=YY^\dagger$ and $\lVert B\rVert_F=\lVert Y\rVert_F=1$. Contracting the physical spins leaves the environment matrix $M=B^\dagger Y$.

Uhlmann’s theorem gives the **unsquared fidelity** of the two matrix product density operators (MPDOs),

$$
F(\rho,\sigma)=\lVert\sqrt\rho\sqrt\sigma\rVert_1=\lVert M\rVert_1
=\max_{Q^\dagger Q=I}\operatorname{Re}\operatorname{Tr}(Q^\dagger M).
$$

The trace norm sums singular values. The Frobenius norm satisfies $\lVert B\rVert_F^2=\operatorname{Tr}(B^\dagger B)$.

| Bound | [Original approach](https://arxiv.org/pdf/2601.13333#page=2) | New calculation |
|---|---|---|
| Lower | Optimize a depth-$t$ sequential circuit. | Choose one $Q$ with a moving memory. Solve its last unitary exactly. |
| Upper | Estimate trace distance and convert it to a fidelity bound. | Bound the overlap for **every** $Q$ with two independent MPOs. |

**We can stop early.** Each candidate gives a bound once we evaluate it on the full inputs. Better optimization can narrow the interval. The inequalities assume exact arithmetic. Our numerical values do not enclose floating-point roundoff.

<details>
<summary>Which inputs does the package accept?</summary>

The inequalities allow complex purifications with a common environment dimension, padding with zeros if necessary. We assume access to the purifications or equivalent contractions. Constructing compact purifications from arbitrary MPDOs is a separate problem.

The [Python implementation](../../src/mpdo_bounds/common.py) takes two real normalized qubit matrix product states (MPS) in a shared noise basis. For Pauli eigenvalues $s_j=\pm1$ and actual error probability $p$, use

$$
h(s_j)=(\sqrt{1-p},s_j\sqrt p),\qquad
B_{s,e}=\psi(s)\prod_j h(s_j)_{e_j}.
$$

Replace $\psi$ by $\phi$ to obtain $Y$. Each spin configuration contributes a real symmetric rank-one matrix to $M$ with a possibly signed weight $\psi(s)\phi(s)$. This symmetry simplifies the circuit optimization.

</details>

[Overview](#tighter-bounds-on-mpdo-fidelity) · [Tensor diagrams, p. 1](../MPDO_fidelity_simplified.pdf) · **[Next → Lower bound](#2-lower-bound)**

---

## 2. Lower bound

**How much of the overlap can we retain in a few qubits?** A unitary $V$ moves a $k$-qubit memory along the environment. Each gate takes one fresh qubit and emits one. Here $N=6$, $k=2$ and the retained $b=3$ qubits include the memory.

![Gates G1, G2 and G3 update the two-qubit memory with qubits 3, 4 and 5. Trace out their three outputs. Keep the memory and qubit 6.](figures/memory.svg)

Choose $Q=V^\dagger(I_d\otimes W)V$ with a unitary $W$ on the retained register. The return pass applies the adjoint gates in reverse order. Tracing the emitted register $d$ leaves a $2^b\times 2^b$ matrix,

$$
Z=\operatorname{Tr}_d(V M V^\dagger),\qquad
L=\max_{W^\dagger W=I}\operatorname{Re}\operatorname{Tr}(W^\dagger Z)=\lVert Z\rVert_1\le F.
$$

For fixed $V$ we solve for $W$ exactly. In these real symmetric examples, $W$ is the matrix sign of $Z$. A backward sweep then updates the gates of $V$ using orthogonality-preserving Cayley steps.

<details>
<summary>Why stopping one gate earlier helps, and how we train the gates</summary>

If $Z=P\Sigma R^\dagger$ is a full singular value decomposition, the optimal unitary is $W=PR^\dagger$. For a Hermitian $Z$, choose either sign on its null space to keep $W$ unitary.

Stop one gate earlier. The larger terminal register can reproduce the previous readout by applying the omitted gate before tracing out one qubit. Thus $L_{b+1}\ge L_b$ for prefixes of the **same** circuit. The dense readout costs $O(2^{3b})$ time and $O(2^{2b})$ storage.

During a sweep we compute the terminal sign, hold it fixed and visit the gates backwards. Each gate occurs twice, so its local objective is quadratic. A preconditioned Cayley step keeps the gate orthogonal. We accept a step only when the training overlap increases.

In the standard run we grow $k$ from 4 to 6 and train with $b=8$. At $N=64$, scoring with $b=11$ leaves 53 gates, each of size $128\times128$, and a $2048\times2048$ readout.

</details>

[Overview](#tighter-bounds-on-mpdo-fidelity) · [Gate updates](../../src/mpdo_bounds/_lower_train.py#L137-L193) · [Full contraction](../../src/mpdo_bounds/lower.py#L95-L119) · **[Next → Upper bound](#3-upper-bound)**

---

## 3. Upper bound

**Fit the second purification and keep the cost of the error.** Choose any two MPOs $A,C$ with a common auxiliary row $a$. Write $Y=A^\dagger C+R$.

![At one site, AB contracts the physical index s. The product A dagger C contracts the auxiliary index a. The open legs of that product match Y.](figures/products.svg)

Using $\langle P,S\rangle=\operatorname{Tr}(P^\dagger S)$, split the overlap for an arbitrary unitary $Q$.

$$
\langle BQ,Y\rangle=\langle ABQ,C\rangle+\langle BQ,R\rangle.
$$

Apply Cauchy–Schwarz twice. Since $\lVert ABQ\rVert_F=\lVert AB\rVert_F$ and $\lVert BQ\rVert_F=1$, the right-hand side below is independent of $Q$.

$$
\boxed{F\le U(A,C)=\lVert AB\rVert_F\,\lVert C\rVert_F+\lVert Y-A^\dagger C\rVert_F.}
$$

We alternate local updates of $A$ and $C$ using a quadratic bound on the cost. No many-body inverse is needed.

<details>
<summary>Can this upper bound reach the exact answer?</summary>

Yes, for full-rank states with unrestricted factors. For any positive definite $H$, set $A=H^{1/2}$ and $C=H^{-1/2}Y$. The residual vanishes and

$$
U=\sqrt{\operatorname{Tr}(\rho H)\operatorname{Tr}(\sigma H^{-1})}.
$$

Take $H=\rho^{-1/2}(\rho^{1/2}\sigma\rho^{1/2})^{1/2}\rho^{-1/2}$. Then $H\rho H=\sigma$ and each trace equals $F$. At finite bond dimension, representing this $H$ and its inverse may be costly. The independent factors let us trade a larger residual against a smaller product.

</details>

[Overview](#tighter-bounds-on-mpdo-fidelity) · [Derivation, pp. 5–7](../MPDO_fidelity_simplified.pdf) · [Upper solver](../../src/mpdo_bounds/upper.py#L262) · **[Next → Training and scoring](#4-training-and-scoring)**

---

## 4. Training and scoring

**How much does optimizing the factors buy us?** On the 64-site Ising $Z$ example we hold the circuit lower bound fixed. Six stages of the upper solver cut the interval width from $0.2085$ to $0.0618$.

![Upper endpoints fall from 0.4827 to 0.3360 as the MPO caps grow, with another two passes at the final caps. The lower endpoint stays at 0.2741.](figures/stages.svg)

**Why keep the residual?** On the stored inputs the product alone is **below** the circuit lower bound of $0.27586$. Adding the residual gives $U_0\simeq 0.2073082+0.1270264=0.3343346$. The plot also includes the input error allowance.

<details>
<summary>One sweep, four scalar contractions and the final score</summary>

1. Fit on cheaper inputs. The lower solver compresses both MPS and the cross MPO. The upper solver compresses only the first MPS during training.
2. Visit $A_j$ and $C_j$ in turn. Bound each local objective by a quadratic that touches it at the current tensor. Apply its Gram matrix by contraction and use preconditioned conjugate gradients for a direction. Accept a step if the training objective decreases.
3. Recontract the chosen circuit and each pair of factors on the original inputs. The upper solver needs only $\lVert AB\rVert_F^2$, $\lVert C\rVert_F^2$, $\lVert A^\dagger C\rVert_F^2$ and $\operatorname{Re}\langle Y,A^\dagger C\rangle$. It also optimizes a scalar multiplier on $C$.
4. Retain the largest rescored lower bound and the smallest rescored upper bound for the same target. The training scores alone cannot certify the full input.

The quadratic in step 2 follows from $2ab\le a^2+b^2$. For any positive $\lambda,t$,

$$
2U(A,C)\le\lambda\lVert AB\rVert_F^2+\lambda^{-1}\lVert C\rVert_F^2
+t^{-1}\lVert Y-A^\dagger C\rVert_F^2+t.
$$

Take $\lambda=\lVert C\rVert_F/\lVert AB\rVert_F$ and $t=\lVert R\rVert_F$ at the current tensors when the norms are positive. This makes the bound tight there. Freeze these weights for one local update, then recompute them.

At fixed bond dimensions, register sizes and iteration counts, the cost of a sweep is linear in $N$. The attainable accuracy can change with $N$.

[Local solve](../../src/mpdo_bounds/upper.py#L130-L186) · [Gram action](../../src/mpdo_bounds/_upper_contractions.py#L74-L105) · [Rescoring](../../src/mpdo_bounds/upper.py#L218-L256)

</details>

<details>
<summary>Which errors are included in the plots?</summary>

For raw endpoints $L_0,U_0$ on the stored inputs, let $\theta$ bound the sum of their fidelity-angle errors relative to the targets. The triangle inequality for the fidelity angle gives

$$
L=\cos\big(\min\{\pi/2,\arccos L_0+\theta\}\big),\quad
U=\cos\big(\max\{0,\arccos U_0-\theta\}\big).
$$

For `Z_64` the stored-input interval is [0.27586, 0.33434]. With $\theta=0.00176231$ radians to the precision shown, it widens to [0.27416, 0.33600]. The last two stages use the same bond caps with four and then two more passes.

Plots and interval tables round endpoints outwards. Derived differences use the archived numbers before display rounding. The forward and reverse contractions provide a numerical consistency check.

</details>

[Overview](#tighter-bounds-on-mpdo-fidelity) · [Stages and budgets](../../benchmarks/README.md#resource-schedules) · [Full scores](../../benchmarks/MPDO_fidelity_benchmarks.csv) · **[Next → Ising](#5-ising-codewords)**

---

## 5. Ising codewords

**Do the two noisy codewords become easier to distinguish as the ring grows?** Compare the lowest two even-parity eigenstates of $H=-\sum_i(X_iX_{i+1}+Z_i)$ after independent Pauli errors of probability $p=0.15$ per site. Smaller fidelity means less overlap.

![For Z noise the interval falls from 0.4482–0.4804 to 0.2741–0.3360. For X noise it rises from 0.7477–0.7645 to 0.7727–0.8072.](figures/ising.svg)

With the Ising input errors included, **$Z$ fidelity decreases** ($U_{64} < L_{24}$) and **$X$ fidelity increases** ($L_{64} > U_{24}$). At 64 sites the two fidelities differ by at least **0.4367**.

The $Z$ data allow a two-size decay exponent between **0.2938 and 0.5717**, consistent with the predicted $1/2$. A test on one codeword pair cannot establish recovery of an arbitrary logical state.

<details>
<summary>What do these sizes say about the predicted inverse square root?</summary>

[Equation (8) and Fig. 3](https://arxiv.org/pdf/2601.13333#page=4) use noise strength $0.30$, twice the error probability used here. The prediction for $Z$ dephasing is $F_Z\propto N^{-1/2}$.

| Sites | Allowed values of $\sqrt N F_Z$ |
|---:|---:|
| 24 | [2.1959, 2.3531] |
| 64 | [2.1933, 2.6880] |

The rescaled intervals overlap. To quantify the remaining uncertainty, define $\alpha_{\mathrm{eff}}=\log(F_{24}/F_{64})/\log(64/24)$. Inserting opposite endpoints gives

$$
\frac{\log(L_{24}/U_{64})}{\log(64/24)}
\le\alpha_{\mathrm{eff}}\le
\frac{\log(U_{24}/L_{64})}{\log(64/24)}.
$$

This allows **[0.2938, 0.5717]**. The predicted $1/2$ is compatible with these data. Two sizes leave other exponents and finite-size drift open.

</details>

[Overview](#tighter-bounds-on-mpdo-fidelity) · [Ising cases](../../benchmarks/README.md#inputs-and-archived-results) · [Data](../../benchmarks/MPDO_fidelity_benchmarks.csv) · **[Next → XXZ](#6-the-xxz-fidelity-correlator)**

---

## 6. The XXZ fidelity correlator

**Can the mixed state retain long-range order?** Start from the zero-magnetization ground state of the periodic XXZ chain. Apply $X_iX_{i+1}$ independently to each bond with probability $q$, giving $\rho_q$. Probe sites half a ring apart,

$$
O=X_{N/4}X_{3N/4},\qquad D_N=F(\rho_q,O\rho_q O).
$$

A nonzero large-distance limit of $D_N$ with a decaying ordinary correlator is the signature of strong-to-weak spontaneous symmetry breaking (SWSSB) we want to test.

| Sites | $\Delta$ | $q$ | Circuit lower | Two-MPO upper |
|---:|---:|---:|---:|---:|
| 24 | 0.5 | 0.10 | 0.3991 | 0.4520 |
| 64 | 0.5 | 0.10 | 0.2727 | 0.3428 |
| 64 | 0.8 | 0.10 | 0.3821 | 0.4406 |

At $\Delta=0.5$ the correlator **falls by at least 0.0563** between these sizes. At $N=64$ increasing $\Delta$ to $0.8$ raises it by at least $0.0393$. A later plateau remains possible.

These bounds apply to the **normalized dual MPS**. Ground-state preparation and dual compression errors still need separate estimates.

<details>
<summary>How the same dephasing code handles two-site errors</summary>

Our sign convention is $H=-\sum_i(S_i^xS_{i+1}^x+S_i^yS_{i+1}^y+\Delta S_i^zS_{i+1}^z)$, with $S^\alpha$ equal to half a Pauli matrix.

For $X$ eigenvalues $x_i$, define a dual spin $s_i=x_i x_{i+1}$. A bond error is diagonal on one dual spin. The probe becomes the product of signs along a string,

$$
x_{N/4}x_{3N/4}=\prod_{j=N/4}^{3N/4-1}s_j.
$$

Every interior $x_j$ occurs twice and cancels. The [case loader](../../src/mpdo_bounds/common.py#L33-L53) multiplies the second MPS by this sign on the central half of the chain. The [Julia Rényi-2 calculation](../../../xxz_init_data.jl#L205-L242) uses a command-line strength equal to $2q$. Use periodic boundaries for both observables.

</details>

[Overview](#tighter-bounds-on-mpdo-fidelity) · [XXZ inputs](../../benchmarks/README.md#inputs-and-archived-results) · **[Next → Refinements](#7-when-the-xxz-intervals-separate)**

---

## 7. When the XXZ intervals separate

**Does doubling the noise change the correlator by a resolvable amount?** Fix $N=64$ and $\Delta=0.5$. Both runs use the same dual MPS. In this basis the two-spin probe is a sign string on the middle half of the chain.

![At q of 0.10 and 0.20 the generic intervals overlap. Two-window and weighted bounds separate them. The refined endpoints nearest one another are 0.327503 and 0.333938.](figures/xxz.svg)

- **Raise the lower bound** with two environment measurements near the ends of the sign string.
- **Lower the upper bound** with a positive metric and an anti-Hermitian correction that preserves the Hermitian part of the overlap.

The refined endpoints are about $0.333938$ for $L(0.20)$ and $0.327503$ for $U(0.10)$. Their difference shows that **the correlator increases by at least 0.0064** on these inputs.

<details>
<summary>Why a strict gap is useful, and what the two refinements assume</summary>

A second layer of independent bond flips with probability $0.125$ takes $q=0.10$ to $0.20$. These flips commute with the probe. Fidelity is monotone under this common channel, so we already expect a nonnegative change. The separated intervals quantify a **strict** change. The separation is small enough that input errors matter.

**Two windows.** Use $Q=S_L\otimes S_R\otimes I$ with two unitary reflections on disjoint windows. The code optimizes one window at a time and acts as identity on the omitted subspace. At $q=0.20$ the lower endpoint rises from about $0.307692$ to $0.333938$.

**Weighted upper bound.** Here $Y=OB$ and $M=B^\dagger Y$ is Hermitian. Subtracting $B^\dagger K B$ with $K^\dagger=-K$ leaves its Hermitian part unchanged. For $H>0$, trace-norm convexity and Cauchy–Schwarz give

$$
F\le\lVert H^{1/2}B\rVert_F\,\lVert H^{-1/2}(Y-KB)\rVert_F.
$$

At $q=0.10$ the upper endpoint falls from about $0.342760$ to $0.327503$. The two windows are optimized afresh. The weighted result rescores a saved witness. These runs use different resources.

[Window construction](../../improvements/FIXED_BLOCKS.md) · [Metric and replay](../../improvements/README.md#why-the-correction-works)

</details>

[Overview](#tighter-bounds-on-mpdo-fidelity) · [Refined results](../../improvements/README.md#results-with-both-options) · **[Next → Matched CPU budget](#8-a-matched-cpu-budget)**

---

## 8. A matched CPU budget

**Can we compare errors without knowing the exact answer?** On the Ising $Z$ inputs, compare our interval with our independent implementation of the [Lee–Moon trace-norm algorithm](https://arxiv.org/abs/2606.11882). We report both results as root fidelities.

| Sites | Our interval on stored inputs | Lee–Moon estimate at cutoff | CPU seconds, ours / LM |
|---:|---:|---:|---:|
| 10 | [0.60653, 0.61238] | 0.596262 | 33.2 / 31.6 |
| 24 | [0.44828, 0.48034] | 0.399450 | 171.0 / 166.1 |
| **128** | **[0.16458, 0.35241]** | **0.023247** | **152.6 / 146.9** |

At 128 sites the estimate $f$ lies below $L$. We can therefore compare its error with that of the midpoint $m=(L+U)/2$.

$$
|F-m|\le (U-L)/2\le 0.09392,\qquad
|F-f|\ge L-f\ge 0.14133.
$$

**The midpoint is closer for every fidelity in the interval.** This comparison concerns one timed pair per size. At 128 sites, 29 of 30 Lee–Moon pole solves were still above tolerance. The converged result remains open.

<details>
<summary>What is matched, and why is this interval wider than the others?</summary>

Each row uses a common input pair and a shared CPU allowance, one logical CPU and one BLAS thread. The schedules differ across rows. The timed run at 128 sites uses only two upper stages, with caps $(8,10)$ and $(16,14)$. The Lee–Moon calculation compresses the cross MPO to bond 12. The [report, p. 2](../../benchmarks/lee_moon/Ising_Z_benchmark.pdf) separates part of the unfinished solve error from the compression error.

The table compares the two methods on the stored inputs. Including the Ising state allowances widens our 128-site interval to **[0.16329, 0.35364]**. The 24-site row is also a separate run from the [Ising application](#5-ising-codewords).

A [longer run](../../benchmarks/lee_moon/extended_lz.py) gives [0.18106, 0.29652] on the same 128-site inputs in 737.5 CPU seconds. It lies outside the matched comparison.

[Input checksums](../../benchmarks/lee_moon/SHA256SUMS) · [Solver schedules](../../benchmarks/lee_moon/paired.py#L21-L40) · [Replay instructions](../../benchmarks/lee_moon/README.md#replay-a-fixed-amount-of-work)

</details>

[Overview](#tighter-bounds-on-mpdo-fidelity) · [Matched data](../../benchmarks/lee_moon/Ising_Z_matched.csv) · [Report](../../benchmarks/lee_moon/Ising_Z_benchmark.pdf) · **[Next → Follow-up](#9-what-is-missing)**

---

## 9. What is missing

**The intervals resolve finite-size changes.** The open questions concern large sizes and errors in the input states.

| Question | Proposed next calculation | What would settle the finite-size test? |
|---|---|---|
| Does $F_Z$ follow $N^{-1/2}$? | Put $N=32,48,64,96,128$ on a common schedule for both axes. Plot $\sqrt N[L_Z,U_Z]$ and $[L_X,U_X]$. | Bound the effective exponent on successive size pairs. Check whether the allowed range narrows around $1/2$. |
| Does the XXZ correlator approach a plateau? | Start at $\Delta=0.5$, $q=0.10$, extend to $N=96,128$, then compare $\Delta=0.3$ and $q=0.20$. | Bound $D_{2N}/D_N$ and compare with the ordinary and [Rényi-2 correlators](../../../xxz_init_data.jl#L205-L242) on the same rings. A single decrease cannot exclude a later plateau. |
| Does the small noise gap survive input errors? | Increase the ground-state and dual MPS bonds separately. Estimate their fidelity-angle errors and widen both intervals. | Check whether the corrected lower bound at $q=0.20$ still exceeds the corrected upper bound at $q=0.10$. |

**Proposed paper outline.** Lead with the direct upper bound and the ten-site comparison. Show the two Ising noise axes together. Use XXZ to demonstrate what a strict interval separation buys us. Keep the matched-budget comparison and specialized refinements in the supplement.

**Decision for discussion.** Do we prioritize a tighter 128-site Ising upper bound or the XXZ input-error calculation? The first sharpens the scaling test. The second determines whether the small gap transfers to the physical chain.

[Back to the opening](#tighter-bounds-on-mpdo-fidelity) · [Algorithm note](../MPDO_fidelity_simplified.pdf) · [Run the examples](../../README.md#run-an-example) · [Repository](../../../README.md)
