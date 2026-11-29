# Mesoscopic transport

A scattering problem is a finite tight-binding region plus semi-infinite leads.

```python
import mesoq.transport as tr

b = tr.Builder()
for x in range(10):
    b.add_site((x,), onsite=0.0)
for x in range(9):
    b.add_hopping(x, x + 1, -1.0)       # peierls=B adds a magnetic field
b.attach_lead(tr.Lead([[0.0]], [[-1.0]], interface=[0]))
b.attach_lead(tr.Lead([[0.0]], [[-1.0]], interface=[9]))
system = b.finalize()

tr.transmission(system, 0.5)            # Caroli formula with a sparse LU solve
tr.transmission_matrix(system, 0.5)     # all pairs (multi-terminal)
tr.ldos(system, 0.5)
```

Each lead computes its retarded self-energy from its Bloch modes when the inter-cell
hopping is invertible, and falls back to Sancho-Rubio decimation otherwise. Results are
cached per energy.

Ready-made devices are available in {mod}`mesoq.transport.systems`: chains, double
barriers, ribbons with arbitrary potentials and shapes, hard-wall and saddle-point QPCs,
and an Aharonov-Bohm ring. {func}`~mesoq.transport.rgf_transmission` implements the
recursive Green's function method for layered systems. Further tools:

* {func}`~mesoq.transport.anderson` and {func}`~mesoq.transport.disorder_average` add
  disorder and average over realisations;
* {func}`~mesoq.transport.finite_temperature_conductance` applies thermal smearing;
* {func}`~mesoq.transport.current` evaluates the Landauer current at finite bias;
* {func}`~mesoq.transport.buttiker_currents` computes multi-terminal currents.
