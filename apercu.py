"""Génère figures/apercu.png (aperçu des trois mini-laboratoires)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from physique.bell import E_local, E_quantique, S
from physique.ion import spectre
from physique.qubit import bloch, population_stationnaire

fig, ax = plt.subplots(1, 3, figsize=(14, 3.6), constrained_layout=True)
d = np.linspace(-1.3, 1.3, 2601)
for nb, col in ((2.0, "#b5651d"), (0.05, "#1f4e79")):
    ax[0].plot(d, spectre(d, nb, 0.1, 0.02, np.pi / (2 * 0.1 * 0.02)), color=col, label=f"n̄ = {nb}")
ax[0].set(title="Ion piégé : bandes latérales", xlabel="Δ / ν", ylabel="P_e")
ax[0].legend()
g = np.linspace(0, np.pi / 2, 400)
ax[1].plot(np.degrees(g), S(E_quantique, g), label="quantique")
ax[1].plot(np.degrees(g), S(E_local, g), label="local")
ax[1].axhline(2, color="k", ls=":")
ax[1].set(title="Bell–CHSH", xlabel="θ (°)", ylabel="S")
ax[1].legend()
t = np.linspace(0, 60, 1500)
u, v, w = bloch(t, 0.0, 2 * np.pi * 0.5, 20.0, 15.0)
ax[2].plot(t, (w + 1) / 2)
ax[2].axhline(population_stationnaire(0.0, 2 * np.pi * 0.5, 20.0, 15.0), color="k", ls=":")
ax[2].set(title="Qubit : Rabi amorti (T₁ = 20 µs, T₂ = 15 µs)", xlabel="t (µs)", ylabel="P_e")
fig.savefig("figures/apercu.png", dpi=120)
