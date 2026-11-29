<!-- python 3.13.18, machine x86_64, processor x86_64, numpy 2.5.3, scipy 1.18.1, qutip 5.3.1, kwant not installed, mesoq 0.1.0 -->

| Case | Size | mesoq (ms) | Reference | Reference (ms) | Speed-up | max abs diff |
|---|---:|---:|---|---:|---:|---:|
| mesolve | 10 | 27.3 | QuTiP | 32.6 | 1.20x | 3.7e-08 |
| mesolve | 20 | 53.5 | QuTiP | 568.7 | 10.63x | 7.3e-08 |
| mesolve | 30 | 129.5 | QuTiP | 4125.5 | 31.85x | 1.1e-07 |
| mesolve | 40 | 234.6 | QuTiP | 27561.8 | 117.47x | 1.5e-07 |
| steadystate | 10 | 3.6 | QuTiP | 16.7 | 4.61x | 5.6e-16 |
| steadystate | 20 | 6.6 | QuTiP | 187.5 | 28.58x | 7.8e-16 |
| steadystate | 30 | 7.5 | QuTiP | 220.7 | 29.26x | 5.1e-16 |
| steadystate | 40 | 10.6 | QuTiP | 692.9 | 65.37x | 4.4e-16 |
| wigner | 10 | 24.4 | QuTiP | 15.7 | 0.64x | 3.6e-16 |
| wigner | 20 | 118.0 | QuTiP | 55.7 | 0.47x | 2.3e-15 |
| wigner | 30 | 219.5 | QuTiP | 130.8 | 0.60x | 2.2e-14 |
| wigner | 40 | 472.7 | QuTiP | 264.5 | 0.56x | 3.0e-13 |
| qpc_transmission | 20 | 12.5 | Kwant | not installed | – | – |
| qpc_transmission | 40 | 30.3 | Kwant | not installed | – | – |
| qpc_transmission | 60 | 469.6 | Kwant | not installed | – | – |
