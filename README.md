<div align="center">

# ⚛️ Physique App

**Trois mini-laboratoires interactifs de physique quantique : ion piégé, inégalités de Bell, qubit de Bloch**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white) ![tests](https://github.com/IsmailaDEH/Ismaila-Physics/actions/workflows/tests.yml/badge.svg)

</div>

<p align="center"><img src="figures/apercu.png" width="100%" alt="Aperçu des trois laboratoires : spectre de bandes latérales d'un ion piégé, paramètre S de Bell–CHSH contre l'angle, oscillations de Rabi amorties d'un qubit"></p>

Application web interactive (Python, Streamlit) pour explorer trois expériences de base des **technologies quantiques** : thermométrie d'un **ion piégé** par bandes latérales, violation des **inégalités de Bell (CHSH)** et dynamique d'un **qubit** avec relaxation T₁ et décohérence T₂ (équations de Bloch).

> **English.** Interactive Streamlit app with three quantum-physics mini-labs: trapped-ion sideband spectroscopy and thermometry, Bell–CHSH inequality violation, and a driven qubit with T₁/T₂ decoherence (optical Bloch equations). Every model is checked against an exact result by automated tests.

**Mots-clés :** physique quantique · ion piégé · Lamb-Dicke · inégalités de Bell · CHSH · qubit · sphère de Bloch · décohérence · simulation numérique · Python · Streamlit

## 🧪 Les laboratoires

| Onglet | Ce qu'on manipule | Ce qu'on observe |
|---|---|---|
| 🪤 **Ion piégé** | Température n̄, paramètre de Lamb-Dicke η, durée d'impulsion | Porteuse et bandes latérales ; la bande rouge s'éteint à l'état fondamental ; n̄ déduit du rapport rouge/bleu, n̄/(n̄+1) |
| 🔗 **Bell–CHSH** | Angle entre réglages, nombre de paires mesurées | S quantique jusqu'à 2√2 contre S ≤ 2 pour un modèle local ; violation en nombre d'écarts-types avec bruit statistique |
| 🌐 **Qubit de Bloch** | Ω, Δ, T₁, T₂ (avec T₂ ≤ 2T₁) | Oscillations de Rabi amorties, trajectoire du vecteur de Bloch dans le plan (v, w), état stationnaire analytique |

Les couplages de l'ion utilisent la formule exacte de Laguerre, Ω(n→m) = Ω e^(−η²/2) η^|m−n| √(n<!/n>!) L_{n<}^{|m−n|}(η²), au-delà de l'approximation de Lamb-Dicke. Les équations de Bloch sont intégrées numériquement et comparées à la solution stationnaire ρ_ee = ½ s/(1+s).

## 🚀 Lancer l'application

```bash
git clone https://github.com/IsmailaDEH/Ismaila-Physics.git
cd Ismaila-Physics
pip install -r requirements.txt
streamlit run app.py
```

## ✅ Tests

```bash
python -m pytest -q      # 8 tests : borne de Tsirelson, borne de Bell, limite de Lamb-Dicke,
                         # bande rouge noire au fondamental, Rabi exact, état stationnaire de Bloch
```

## 📦 Bibliothèque `mesoq`

Le dossier [`mesoq/`](mesoq/) contient une bibliothèque Python open source (licence MIT,
prévue pour PyPI) qui simule le transport quantique mésoscopique et la dynamique de
systèmes ouverts avec bruit réaliste :

* **systèmes ouverts** : Lindblad, sauts quantiques, Bloch-Redfield, spectres d'émission ;
* **bruit** : spectres blanc, lorentzien, ohmique et 1/f, fonctions de filtre (Ramsey,
  écho, CPMG), canaux de Kraus ;
* **qubits de chat** : dissipation à deux photons, chat de Kerr, taux de bit-flip et de
  phase-flip ;
* **transport** : fonctions de Green, formule de Landauer-Büttiker, QPC, anneau
  d'Aharonov-Bohm, désordre d'Anderson.

Le dossier contient aussi cinq notebooks qui reproduisent des résultats connus, une
documentation Sphinx (HTML et PDF), des benchmarks contre QuTiP et Kwant, et une CI
dédiée. Voir [`mesoq/README.md`](mesoq/README.md).

## 📁 Organisation

```
Ismaila-Physics/
├── app.py              # point d'entrée : configuration et navigation
├── pages/              # laboratoires.py (3 onglets) · projets.py (mes simulations)
├── physique/           # modèles : ion.py, bell.py, qubit.py
├── tests/              # pytest, lancés par GitHub Actions
├── apercu.py           # génère figures/apercu.png (figures/projets/ : images de la page Projets)
├── requirements.txt
└── mesoq/              # bibliothèque Python (src/, tests/, docs/, notebooks/, benchmarks/)
```

Les versions complètes de ces modèles (solveur de Lindblad, refroidissement par bande latérale, données « mesurées » et ajustées) sont dans mon dépôt principal [IsmailaDEH/Ismaila](https://github.com/IsmailaDEH/Ismaila), projets 08, 11 et 12. Voir aussi le [simulateur de qubit de chat](https://github.com/IsmailaDEH/cat-qubit-simulator).

---

<div align="center"><sub>Ismaila AMADOU DEH · M2 Théories Quantiques (QAT), Université de Tours · Licence MIT</sub></div>
