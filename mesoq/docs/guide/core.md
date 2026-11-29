# Operators, states and superoperators

{class}`~mesoq.Operator` is the central data structure. It wraps either a dense
`numpy.ndarray` or a `scipy.sparse.csr_matrix`, together with the subsystem dimensions
`dims = (row_dims, col_dims)`:

| Object | `shape` | `dims` |
|---|---|---|
| qubit operator | `(2, 2)` | `((2,), (2,))` |
| qubit ⊗ 10-level cavity operator | `(20, 20)` | `((2, 10), (2, 10))` |
| ket on the same space | `(20, 1)` | `((2, 10), (1,))` |

Operators are immutable. Arithmetic (`+`, `-`, scalar `*`, `/`) and the matrix product
`@` return new objects. Results stay sparse while that pays off, and small or dense
results are converted to dense storage automatically
({data}`mesoq.core.backend.DENSE_THRESHOLD`).

Useful methods include {meth}`~mesoq.Operator.dag`, {meth}`~mesoq.Operator.tr`,
{meth}`~mesoq.Operator.expm`, {meth}`~mesoq.Operator.eigenstates`,
{meth}`~mesoq.Operator.ptrace` and {meth}`~mesoq.Operator.permute`.

## Superoperators

{func}`~mesoq.spre`, {func}`~mesoq.spost`, {func}`~mesoq.sprepost`,
{func}`~mesoq.dissipator` and {func}`~mesoq.liouvillian` build
{class}`~mesoq.SuperOperator` objects in the column-stacking convention. Applying one to
an operator (`L @ rho`) returns an operator, and
{meth}`~mesoq.SuperOperator.eigenvalues` gives the Liouvillian spectrum used for decay
rates.

## Time dependence

Hamiltonians may be given as `[H0, (H1, f1), (H2, f2)]` with callables `f_k(t)`, or as a
{class}`~mesoq.TimeDependentOperator`.
