# Two-window lower bound for the XXZ probe

[The XXZ example in the talk](../docs/talk/README.md#7-when-the-xxz-intervals-separate) combines this lower bound with the [weighted upper bound](README.md#why-the-correction-works).

The probe flips the sign on the middle half of the dual spin chain. A measurement on the environment near either end of this string is sensitive to that change. This optional method uses those locations explicitly. It gives a second lower bound, independently of the sequential circuit.

Run from `variational_bounds/` after installing the package.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python improvements/fixed_blocks.py Q_64
python improvements/fixed_blocks.py Q_64_q20
python improvements/fixed_blocks.py T_64
```

The script constructs the two measurements from the saved input at every run. It needs no trained checkpoint.

| Case | Window width | Max Hamming weight | Angle (rad) | Subspace size | Circuit (archive) | Two windows |
|---|---:|---:|---:|---:|---:|---:|
| Q_64 | 12 | 5 | 0.21 | 1,586 | 0.272747 | 0.275536 |
| Q_64_q20 | 12 | 5 | 0.31 | 1,586 | 0.307692 | 0.333938 |
| T_64 | 14 | 4 | 0.23 | 1,471 | 0.382155 | 0.383536 |

For Q_64, the historical best of 0.278079 used a larger measurement with additional conditional operations. The 12-site choice above costs less to evaluate. For the other two cases the two-window results reproduce the archived lower references. The circuit and the measurements have different resource budgets.

## Construction

Let $M=B^\dagger Y$ be the cross matrix of two purifications and $F=\lVert M\rVert_1$ the root fidelity. Center disjoint windows of even width $w$ at the cuts before sites $N/4$ and $3N/4$, using zero-based indexing. Choose Hermitian unitary reflections $S_L,S_R$ on these windows and let $I$ act on all the remaining environment qubits. Uhlmann's theorem gives

$$
\left|\operatorname{Tr}[(S_L \otimes S_R \otimes I)M]\right|\le F,
$$

where the tensor factors are ordered by window. Start with $S_L=I$ and optimize $S_R$, then hold $S_R$ fixed and optimize $S_L$.

With the other window fixed, contracting the remaining sites gives real signed weights $p_t$ for local spin strings $t$ of length $w$. The corresponding environment vectors $h_t$ are tensor products of the two-component rows of `env`. Rotate the environment basis of each qubit by the angle in the table and keep the strings of Hamming weight at most the given cutoff. Let $P$ have those orthonormal basis vectors as columns and let row $t$ of $V$ equal $h_t^T P$. Form

$$
J=V^T\operatorname{diag}(p)V,\qquad
S=I-2P V_- V_-^T P^T,
$$

where the columns of $V_-$ span the strictly negative eigenspace of $J$. The reflection has eigenvalue $+1$ on the entire omitted subspace, so its expectation is $1-2\lVert V_{t,:} V_-\rVert_2^2$. This keeps the contribution of every discarded component. The script checks the result in both contraction directions.

The basis has $2^w$ rows and $d$ columns, where $d$ is the subspace size in the table. Storage grows as $O(2^w d+d^2)$ in addition to the MPS environments. The dense eigensolve costs $O(d^3)$. Keep $w$ small on memory-limited machines. These numerical bounds concern the normalized dual input MPS.
