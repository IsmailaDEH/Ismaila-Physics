"""Physique App — mini-laboratoires interactifs.   streamlit run app.py"""

import inspect

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from physique.bell import E_local, E_quantique, S, S_mesure
from physique.ion import spectre
from physique.qubit import bloch, population_stationnaire

st.set_page_config(
    page_title="Physique App · Mini-laboratoires de physique quantique",
    page_icon="⚛️",
    layout="wide",
    menu_items={
        "About": "**Physique App** : trois mini-laboratoires interactifs de physique quantique "
                 "(ion piégé et bandes latérales, inégalités de Bell–CHSH, qubit de Bloch avec "
                 "T₁/T₂), par Ismaila Amadou Deh, M2 Théories Quantiques, Université de Tours. "
                 "Code et tests : https://github.com/IsmailaDEH/Ismaila-Physics",
        "Get help": "https://github.com/IsmailaDEH/Ismaila-Physics#readme",
        "Report a bug": "https://github.com/IsmailaDEH/Ismaila-Physics/issues",
    },
)

# Graphiques lisibles par tous : textes plus grands et palette Okabe-Ito
# (distinguable par les personnes daltoniennes).
plt.rcParams.update({
    "font.size": 11,
    "axes.prop_cycle": plt.cycler(color=["#0072B2", "#D55E00", "#009E73", "#CC79A7"]),
})

# Texte alternatif des figures pour les lecteurs d'écran (paramètre `alt`
# des versions récentes de Streamlit ; ignoré sur les plus anciennes).
_ALT = "alt" in inspect.signature(st.pyplot).parameters


def afficher(fig, alt, zone=st):
    """Affiche une figure Matplotlib avec sa description, puis libère la mémoire."""
    zone.pyplot(fig, **({"alt": alt} if _ALT else {}))
    plt.close(fig)


# Petits écrans : marges réduites et titres plus compacts (Streamlit empile déjà
# les colonnes sous ~640 px de large).
st.markdown("""
<style>
@media (max-width: 640px) {
  .block-container {padding: 1.2rem 0.8rem 2rem 0.8rem;}
  h1 {font-size: 1.7rem !important;}
  h3 {font-size: 1.15rem !important;}
  [data-testid="stMetricValue"] {font-size: 1.4rem;}
  .stTabs [data-baseweb="tab"] {padding-left: 0.4rem; padding-right: 0.4rem;}
}
</style>
""", unsafe_allow_html=True)
st.title("⚛️ Physique App")
st.caption("Trois mini-laboratoires de physique quantique, par Ismaila Amadou Deh "
           "(M2 Théories Quantiques, Université de Tours). Code et tests : "
           "[github.com/IsmailaDEH/Ismaila-Physics](https://github.com/IsmailaDEH/Ismaila-Physics)")

ion_tab, bell_tab, qubit_tab = st.tabs(["🪤 Ion piégé", "🔗 Bell–CHSH", "🌐 Qubit de Bloch"])

# --------------------------------------------------------------------------- #
with ion_tab:
    st.subheader("Spectre de bandes latérales d'un ion piégé")
    c = st.columns(3)
    nbar = c[0].slider("Nombre moyen de phonons n̄", 0.0, 10.0, 2.0, 0.05,
                        help="Température du mouvement de l'ion (état thermique).")
    eta = c[1].slider("Paramètre de Lamb-Dicke η", 0.02, 0.5, 0.1, 0.01,
                       help="Force du couplage entre le laser et le mouvement de l'ion.")
    aire = c[2].slider("Durée d'impulsion (en π/(ηΩ))", 0.1, 2.0, 0.5, 0.05,
                        help="0,5 correspond à une impulsion π sur la bande latérale pour n = 1.")
    omega = 0.02
    t = aire * np.pi / (eta * omega)
    d = np.linspace(-1.3, 1.3, 2601)
    P = spectre(d, nbar, eta, omega, t)
    fig, ax = plt.subplots(figsize=(8, 3.8), constrained_layout=True)
    ax.plot(d, P)
    ax.set(xlabel="désaccord Δ / ν", ylabel="probabilité d'excitation P_e", ylim=(0, 1.02))
    afficher(fig, f"Spectre de l'ion : probabilité d'excitation en fonction du désaccord, "
                  f"avec la porteuse en Δ = 0, la bande rouge en Δ = −ν et la bande bleue "
                  f"en Δ = +ν, pour n̄ = {nbar:.2f} et η = {eta:.2f}.")
    i_r, i_b = np.argmin(abs(d + 1)), np.argmin(abs(d - 1))
    r = P[i_r] / P[i_b] if P[i_b] > 0 else np.nan
    c = st.columns(3)
    c[0].metric("Pic rouge", f"{P[i_r]:.3f}")
    c[1].metric("Pic bleu", f"{P[i_b]:.3f}")
    c[2].metric("n̄ déduit de r/(1 − r)", f"{r / (1 - r):.3f}" if r < 1 else "—")
    st.markdown("La bande rouge (Δ = −ν) retire un phonon : elle s'éteint quand l'ion "
                "est refroidi dans son état fondamental. Le rapport rouge/bleu donne la "
                "température : P_rouge/P_bleue = n̄/(n̄ + 1) pour un état thermique.")

# --------------------------------------------------------------------------- #
with bell_tab:
    st.subheader("Inégalité CHSH : mécanique quantique contre réalisme local")
    c = st.columns(2)
    theta_deg = c[0].slider("Angle θ entre réglages (°)", 0.0, 90.0, 45.0, 0.5,
                            help="Réglages a = 0, b = θ, a′ = 2θ, b′ = 3θ ; violation maximale à 45°.")
    tirs = c[1].select_slider("Paires mesurées par corrélation", [100, 1000, 10_000, 100_000], 1000,
                              help="Plus de paires : bruit statistique plus faible.")
    th = np.radians(theta_deg)
    grid = np.linspace(0, np.pi / 2, 400)
    fig, ax = plt.subplots(figsize=(8, 3.8), constrained_layout=True)
    ax.plot(np.degrees(grid), S(E_quantique, grid), lw=2, label="singulet (quantique)")
    ax.plot(np.degrees(grid), S(E_local, grid), ls="-.", lw=2, label="variables cachées locales")
    ax.axhline(2, color="k", ls=":", label="borne de Bell S = 2")
    ax.axhline(2 * np.sqrt(2), color="gray", ls="--", lw=1, label="Tsirelson 2√2")
    ax.axvline(theta_deg, color="C3", lw=1)
    ax.set(xlabel="θ (°)", ylabel="S")
    ax.legend(fontsize=9)
    afficher(fig, f"Paramètre S de CHSH en fonction de θ : la courbe quantique dépasse la "
                  f"borne de Bell S = 2 et atteint 2√2 à 45°, la courbe locale reste sous 2. "
                  f"Valeur à θ = {theta_deg:.1f}° : S = {S(E_quantique, th):.3f}.")
    s, err = S_mesure(th, tirs, np.random.default_rng())
    c = st.columns(3)
    c[0].metric("S théorique", f"{S(E_quantique, th):.3f}")
    c[1].metric("S « mesuré »", f"{s:.3f} ± {err:.3f}")
    c[2].metric("Violation", f"{(s - 2) / err:+.1f} σ")

# --------------------------------------------------------------------------- #
with qubit_tab:
    st.subheader("Qubit piloté avec relaxation (T₁) et décohérence (T₂)")
    c = st.columns(4)
    omega = c[0].slider("Rabi Ω (2π MHz)", 0.0, 2.0, 0.5, 0.05,
                        help="Amplitude de la commande qui fait tourner le qubit.")
    delta = c[1].slider("Désaccord Δ (2π MHz)", -1.0, 1.0, 0.0, 0.05,
                        help="Écart entre la fréquence de commande et celle du qubit.")
    T1 = c[2].slider("T₁ (µs)", 1.0, 100.0, 20.0, 1.0, help="Temps de relaxation (perte d'énergie).")
    T2 = c[3].slider("T₂ (µs)", 0.5, 2 * T1, min(15.0, 2 * T1), 0.5,
                     help="Temps de décohérence ; toujours T₂ ≤ 2T₁.")
    t = np.linspace(0, 60, 1500)
    u, v, w = bloch(t, 2 * np.pi * delta, 2 * np.pi * omega, T1, T2)
    # Deux figures dans deux colonnes : côte à côte sur ordinateur, l'une sous
    # l'autre sur téléphone (au lieu de deux panneaux écrasés dans une seule image).
    g, d = st.columns(2)
    fig, ax = plt.subplots(figsize=(5, 4), constrained_layout=True)
    ax.plot(t, (w + 1) / 2)
    ax.axhline(population_stationnaire(2 * np.pi * delta, 2 * np.pi * omega, T1, T2),
               color="k", ls=":", label="état stationnaire")
    ax.set(xlabel="t (µs)", ylabel="population excitée", ylim=(0, 1))
    ax.legend()
    afficher(fig, "Population excitée du qubit en fonction du temps : oscillations de Rabi "
                  "amorties qui convergent vers la valeur stationnaire en pointillés.", g)
    fig, ax = plt.subplots(figsize=(5, 4), constrained_layout=True)
    ax.plot(u, w, lw=0.8)
    ax.set(xlabel="u", ylabel="w", aspect="equal", xlim=(-1.05, 1.05), ylim=(-1.05, 1.05),
           title="trajectoire dans le plan (u, w)")
    ax.add_patch(plt.Circle((0, 0), 1, fill=False, color="gray", lw=0.5))
    afficher(fig, "Trajectoire du vecteur de Bloch projetée dans le plan (u, w), à "
                  "l'intérieur du cercle unité.", d)
    st.markdown("Contrainte physique : T₂ ≤ 2T₁ (la relaxation détruit aussi la cohérence).")
