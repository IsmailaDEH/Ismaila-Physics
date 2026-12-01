"""Page « Projets » : mes simulations de physique quantique, avec leurs résultats clés."""

import inspect
from pathlib import Path

import streamlit as st

FIG = Path(__file__).resolve().parent.parent / "figures" / "projets"
# Texte alternatif des images (paramètre `alt` des versions récentes de Streamlit).
_ALT = "alt" in inspect.signature(st.image).parameters

DEPOT = "https://github.com/IsmailaDEH/Ismaila/tree/main/projets/"

PROJETS = [
    {
        "titre": "🪤 Ion piégé : bandes latérales et refroidissement laser",
        "image": "ion.png",
        "legende": "Spectre de bandes latérales d'un ion piégé (porteuse, bande rouge, bande bleue).",
        "resume": "Couplage entre le qubit optique d'un ion et son mouvement dans le piège, "
                  "thermométrie par bandes latérales et refroidissement jusqu'à l'état "
                  "fondamental, avec un solveur de Lindblad écrit moi-même.",
        "resultat": "Couplages exacts (formule de Laguerre) à 6 × 10⁻¹⁵ ; n̄ mesuré = 1,002 "
                    "pour n̄ vrai = 1.",
        "methodes": "Liouvillien, Lamb-Dicke, formule de Laguerre",
        "lien": DEPOT + "12-ion-piege-bandes-laterales",
    },
    {
        "titre": "⚛️ Décohérence d'un qubit : équation de Lindblad",
        "image": "lindblad.png",
        "legende": "Franges de Ramsey « mesurées » (400 tirs par point) et leur enveloppe en T₂.",
        "resume": "Qubit ouvert simulé avec un solveur de Lindblad maison, puis T₁ et T₂ "
                  "« mesurés » par ajustement, avec le bruit de projection d'une vraie mesure.",
        "resultat": "T₂ = 17,14 ± 0,09 µs extrait des données simulées (valeur injectée : 17,14 µs).",
        "methodes": "Lindblad, RK4 maison, ajustements",
        "lien": DEPOT + "11-qubit-decoherence-lindblad",
    },
    {
        "titre": "🔗 Inégalités de Bell–CHSH",
        "image": "bell.png",
        "legende": "Distribution de S sur 500 expériences simulées (1 000 paires par réglage).",
        "resume": "Prolongement de mon stage de M1 (modèle de Freund, variables cachées "
                  "fermioniques) : une théorie locale peut-elle reproduire les corrélations "
                  "quantiques ?",
        "resultat": "S = 2,848 ± 0,014, soit une violation de la borne locale de 60 écarts-types.",
        "methodes": "Règle de Born, variables cachées, optimisation",
        "lien": DEPOT + "08-inegalites-bell-chsh",
    },
    {
        "titre": "🔬 Modèle de Hubbard : transition de Mott",
        "image": "hubbard.png",
        "legende": "Gap de charge de l'isolant de Mott : diagonalisation exacte contre solution de Lieb-Wu.",
        "resume": "Résolution exacte du modèle de Hubbard 1D (jusqu'à 63 504 états), "
                  "comparaison à la solution de Bethe et magnétisme de Heisenberg.",
        "resultat": "Bethe ansatz retrouvé à 1,7 % (taille finie) ; J = 4t²/U retrouvé "
                    "(rapport des gaps 0,998).",
        "methodes": "Diagonalisation exacte, Lanczos",
        "lien": DEPOT + "10-modele-hubbard-diagonalisation-exacte",
    },
    {
        "titre": "🐈 Simulateur de qubit de chat bosonique",
        "image": "cat.png",
        "legende": "Fonctions de Wigner de |C+⟩ et |C−⟩ (α = 2) et de |C+⟩ (α = 1).",
        "resume": "États chats, fonction de Wigner exacte, porte Z sur un chat de Kerr et "
                  "protection exponentielle contre les bit-flips, avec application Streamlit.",
        "resultat": "Porte Z à 99,91 % (α = 2) ; temps de bit-flip × 5,6 × 10⁵ entre "
                    "|α|² = 1 et 6.",
        "methodes": "Liouvillien, secteurs de parité, Wigner par Laguerre",
        "lien": "https://github.com/IsmailaDEH/cat-qubit-simulator",
    },
]

st.title("📚 Mes simulations quantiques")
st.markdown(
    "Les mini-laboratoires de cette application sont des versions allégées de projets "
    "plus complets. Chacun part des équations, est validé contre une solution exacte et "
    "s'accompagne de tests automatiques."
)

# Deux cartes par rangée sur ordinateur ; Streamlit les empile sur téléphone.
for i in range(0, len(PROJETS), 2):
    colonnes = st.columns(2)
    for col, p in zip(colonnes, PROJETS[i:i + 2]):
        with col.container(border=True):
            st.subheader(p["titre"])
            st.image(str(FIG / p["image"]), caption=p["legende"],
                     **({"alt": p["legende"]} if _ALT else {}))
            st.markdown(p["resume"])
            st.markdown(f"**Résultat clé :** {p['resultat']}")
            st.caption(f"Méthodes : {p['methodes']}")
            st.link_button("Voir le code sur GitHub", p["lien"])
