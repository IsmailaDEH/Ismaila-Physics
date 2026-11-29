# Time evolution

| Solver | Equation | Notes |
|---|---|---|
| {func}`~mesoq.sesolve` | $\dot\psi = -iH(t)\psi$ | kets |
| {func}`~mesoq.mesolve` | Lindblad | `method="expm"` (Krylov) for constant generators |
| {func}`~mesoq.mcsolve` | quantum jumps | reproducible seeds per trajectory, error bars in `stats["expect_sem"]` |
| {func}`~mesoq.brsolve` | Bloch-Redfield | arbitrary spectra $S(\omega)$, secular or not |
| {func}`~mesoq.steadystate` | $\mathcal L\rho = 0$ | `direct`, `iterative` (ILU-LGMRES), `svd` |
| {func}`~mesoq.correlation_2op_1t`, {func}`~mesoq.spectrum` | quantum regression | emission spectra by direct solves |

All time-domain solvers share {class}`~mesoq.SolverOptions` and return a frozen
{class}`~mesoq.Result`. `e_ops` may be a list (keys `0, 1, …`) or a dict (keys are your
names). When no `e_ops` are given, the states are stored.

```python
opts = mq.SolverOptions(method="BDF", rtol=1e-8, atol=1e-10, store_states=True)
res = mq.mesolve(H, rho0, tlist, c_ops, {"n": mq.num(N)}, opts)
res.expect["n"], res.states[-1], res.stats["wall_time"]
```

Use `BDF` or `Radau` for stiff problems, such as strong engineered dissipation next to
weak decoherence. For constant generators and many output times, `expm` is often the
fastest option.
