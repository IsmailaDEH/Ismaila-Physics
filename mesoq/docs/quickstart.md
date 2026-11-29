# Quick start

## Operators and states

```python
import numpy as np
import mesoq as mq

a = mq.destroy(20)                     # sparse annihilation operator
psi = mq.coherent(20, 1.5)             # ket
rho = mq.ket2dm(psi)                   # density matrix
mq.expect(a.dag() @ a, rho)            # 2.25
qubit_cavity = mq.tensor(mq.sigmaz(), mq.qeye(20))
qubit_cavity.dims                      # ((2, 20), (2, 20))
```

The {class}`~mesoq.Operator` class is immutable. It stores its matrix densely or in CSR
format and keeps track of the subsystem dimensions.

## Master equation

```python
H = 0.5 * mq.sigmax()                                   # Rabi drive, Omega = 1
c_ops = mq.NoiseModel(T1=20.0, T2=10.0).collapse_ops()  # amplitude + phase damping
t = np.linspace(0, 50, 501)
res = mq.mesolve(H, mq.basis(2, 0), t, c_ops, {"z": mq.sigmaz()})
res.expect["z"]          # damped Rabi oscillations
mq.steadystate(H, c_ops) # long-time limit
```

The other solvers return the same {class}`~mesoq.Result` object:

* {func}`~mesoq.sesolve` integrates the Schrödinger equation;
* {func}`~mesoq.mcsolve` unravels the master equation into quantum-jump trajectories;
* {func}`~mesoq.brsolve` solves the Bloch-Redfield equation with coloured noise spectra.

## Coloured noise and dynamical decoupling

```python
from mesoq import noise
spec = noise.OneOverF(amplitude=1e-3, omega_ir=1e-4, omega_uv=1e2)
t = np.linspace(0, 200, 50)
ramsey = noise.coherence_decay(spec, t)              # free induction decay
echo = noise.coherence_decay(spec, t, n_pulses=1)    # Hahn echo
cpmg = noise.coherence_decay(spec, t, n_pulses=8)    # CPMG-8
```

## Cat qubit

The phase-flip rate is close to $\Gamma_Z \simeq 2\kappa_1\lvert\alpha\rvert^2$, while the bit-flip
rate $\Gamma_X$ is suppressed exponentially in $\lvert\alpha\rvert^2$.

```python
from mesoq import bosonic
cat = bosonic.TwoPhotonDissipation(N=30, alpha=2.0, kappa_2=1.0, kappa_1=1e-3)
cat.rates()      # bit flip (exponentially small) and phase flip
W = mq.wigner(bosonic.cat_state(30, 2.0), np.linspace(-4, 4, 201), np.linspace(-4, 4, 201))
```

## Landauer transport

```python
import mesoq.transport as tr
qpc = tr.systems.qpc(width=60, length=60, V0=0.4, omega_x=0.08, omega_y=0.16)
tr.transmission(qpc, energy=0.9)              # ≈ 3 (three open channels)
tr.buttiker_qpc(0.9, 0.4, 0.08, 0.16)         # analytic saddle-point result

b = tr.Builder()                              # custom devices
i = b.add_site((0, 0), onsite=0.0)
```
