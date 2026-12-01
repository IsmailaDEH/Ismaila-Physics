"""Physique App — mini-laboratoires interactifs.   streamlit run app.py

Point d'entrée : configuration commune, puis navigation entre les pages
« Laboratoires » (pages/laboratoires.py) et « Projets » (pages/projets.py).
"""

import streamlit as st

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
pages = st.navigation([
    st.Page("pages/laboratoires.py", title="Laboratoires", icon="⚛️", default=True),
    st.Page("pages/projets.py", title="Projets", icon="📚"),
])
pages.run()
