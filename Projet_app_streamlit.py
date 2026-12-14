# -*- coding: utf-8 -*-
"""
Interface web (Streamlit) pour estimation_lecture.py

Lancer (depuis la racine du projet) :
    pip install streamlit pypdf
    streamlit run src/app_streamlit.py

1) importez un PDF (ou collez un texte) ;  2) le résultat s'affiche juste en dessous.
Le modèle est entraîné une seule fois au démarrage (mis en cache).
"""
from __future__ import annotations

import io
import os
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.base import clone

sys.path.insert(0, str(Path(__file__).resolve().parent))
import estimation_lecture as el  # noqa: E402

warnings.filterwarnings("ignore")

st.set_page_config(page_title="Temps de lecture", page_icon="📖", layout="wide")

# ------------------------------------------------------------------ STYLE ---
st.markdown(
    """
<style>
.block-container {padding-top: 2rem; max-width: 1150px;}
[data-testid="stAppDeployButton"] {display: none;}
.hero {padding: 1.6rem 1.8rem; border-radius: 18px; margin-bottom: 1.2rem;
       background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 55%, #db2777 100%); color: white;}
.hero h1 {margin: 0; font-size: 2.1rem; color: white;}
.hero p {margin: .4rem 0 0 0; opacity: .92; font-size: 1.02rem;}
.card {border-radius: 16px; padding: 1.1rem 1.2rem; border: 1px solid rgba(128,128,128,.25);
       background: rgba(128,128,128,.07); height: 100%;}
.card .label {font-size: .8rem; text-transform: uppercase; letter-spacing: .06em; opacity: .7;}
.card .value {font-size: 2.1rem; font-weight: 700; line-height: 1.15; margin-top: .2rem;}
.card .sub {font-size: .85rem; opacity: .75; margin-top: .25rem;}
.badge {display:inline-block; padding: .25rem .8rem; border-radius: 999px; font-weight: 600; font-size: .95rem;}
.b-facile {background: rgba(16,185,129,.18); color: #059669;}
.b-moyen  {background: rgba(245,158,11,.20); color: #b45309;}
.b-dur    {background: rgba(239,68,68,.18);  color: #dc2626;}
</style>
""",
    unsafe_allow_html=True,
)
st.markdown(
    """<div class="hero"><h1>📖 Estimateur de temps de lecture</h1>
<p>Importez un PDF : le modèle estime son temps de lecture et sa complexité, en tenant compte de la
densité technique et de la longueur des phrases, pas seulement du nombre de mots.</p></div>""",
    unsafe_allow_html=True,
)


# --------------------------------------------------------------- UTILITAIRES --
def fmt_duree(minutes: float) -> str:
    s = int(round(minutes * 60))
    if s < 60:
        return f"{s} s"
    m, s = divmod(s, 60)
    if m < 60:
        return f"{m} min {s:02d} s" if m < 10 else f"{m} min"
    h, m = divmod(m, 60)
    return f"{h} h {m:02d} min"


def carte(label: str, valeur: str, sous: str = "") -> str:
    return (f'<div class="card"><div class="label">{label}</div>'
            f'<div class="value">{valeur}</div><div class="sub">{sous}</div></div>')


def badge(niveau: str) -> str:
    cls = "b-facile" if niveau.startswith("facile") else "b-moyen" if niveau.startswith("inter") else "b-dur"
    return f'<span class="badge {cls}">{niveau}</span>'


@st.cache_resource(show_spinner=False)
def entrainer(n_docs: int, seed: int, donnees: bytes | None, suffixe: str):
    """Entraîne et évalue les 6 modèles UNE fois (même protocole que le script)."""
    chemin = None
    if donnees:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffixe) as f:
            f.write(donnees)
            chemin = f.name
    brut = el.charger_dataset(chemin, n_docs, seed)
    df, rapport = el.preparer_dataset(brut)
    train, test = el.split_par_groupe(df, seed)
    el.controle_fuite(train, test)
    actives = [c for c in el.FEATURES if df[c].notna().any()]
    modeles = el.construire_modeles(seed, actives)
    Xtr, ytr, Xte, yte = train[el.FEATURES], train[el.CIBLE], test[el.FEATURES], test[el.CIBLE]
    lignes = []
    for nom, m in modeles.items():
        ligne, _, _ = el.evaluer_modele(nom, m, Xtr, ytr, Xte, yte, train["doc_id"])
        lignes.append(ligne)
    res = pd.DataFrame(lignes).sort_values("mae_cv").reset_index(drop=True)
    finaux = {nom: clone(m).fit(df[el.FEATURES], df[el.CIBLE]) for nom, m in modeles.items()}
    return dict(res=res, finaux=finaux, rapport=rapport, n_train=len(train), n_test=len(test),
                n_docs=df["doc_id"].nunique(), reel=bool(donnees))


# ------------------------------------------------------------------ SIDEBAR --
with st.sidebar:
    st.header("⚙️ Paramètres")
    profil = st.radio(
        "Priorité du choix de modèle",
        list(el.PROFILS), index=1,
        format_func=lambda p: {"precision": "🎯 Précision d'abord", "equilibre": "⚖️ Équilibré",
                               "frugal": "🍃 Frugal (rapide / léger)"}[p])
    with st.expander("Données d'entraînement"):
        n_docs = st.slider("Documents synthétiques", 200, 1000, 600, 100)
        seed = st.number_input("Seed", value=el.SEED, step=1)
        csv = st.file_uploader("CSV/JSON réel (optionnel)", type=["csv", "json"],
                               help="Colonnes : texte + temps_lecture_min")
    st.caption("Sans fichier réel, un jeu synthétique reproductible est généré.")

donnees = csv.getvalue() if csv else None
suffixe = Path(csv.name).suffix if csv else ".csv"
with st.spinner("Entraînement et évaluation des 6 modèles (une seule fois)…"):
    etat = entrainer(int(n_docs), int(seed), donnees, suffixe)

res = etat["res"]
choix, scores, explication = el.decider_modele(res, el.PROFILS[profil], verbose=False)
with st.sidebar:
    modele_nom = st.selectbox("Modèle utilisé", list(res["modele"]),
                              index=list(res["modele"]).index(choix),
                              help=f"Par défaut : le modèle retenu par la décision multicritère ({choix}).")
    st.success(f"Retenu par la décision : **{choix}**")
modele = etat["finaux"][modele_nom]

# ------------------------------------------------------------------ ONGLETS --
tab_res, tab_cmp, tab_dec, tab_lim = st.tabs(
    ["📄 Analyser un document", "📊 Comparaison des modèles", "🧭 Décision", "⚠️ Limites"])

with tab_res:
    source = st.radio("Source", ["Importer un PDF", "Coller un texte"], horizontal=True,
                      label_visibility="collapsed")
    resultat, nom_doc, erreur = None, "", None

    if source == "Importer un PDF":
        pdf = st.file_uploader("Déposez votre PDF ici", type=["pdf"])
        if pdf is not None:
            nom_doc = pdf.name
            with st.spinner("Lecture du PDF et estimation…"):
                tmp = None
                try:
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as f:
                        f.write(pdf.getvalue())
                        tmp = f.name
                    with warnings.catch_warnings(record=True) as w:
                        warnings.simplefilter("always")
                        resultat = el.predire_pdf(modele, tmp)
                    for ww in w:
                        resultat.setdefault("avertissements", []).append(str(ww.message))
                except el.PdfIndisponible:
                    erreur = "La bibliothèque **pypdf** n'est pas installée : `pip install pypdf`."
                except el.PdfSansTexte as exc:
                    erreur = f"{exc} Essayez un PDF avec du texte sélectionnable, ou passez par un OCR."
                except Exception as exc:  # fichier corrompu, etc.
                    erreur = f"Impossible d'analyser ce PDF : {exc}"
                finally:
                    if tmp and os.path.exists(tmp):
                        os.remove(tmp)
    else:
        texte = st.text_area("Collez un texte (60 mots minimum pour une estimation fiable)", height=200)
        if texte.strip():
            nom_doc = "texte collé"
            try:
                resultat = el.predire_texte(modele, texte)
            except ValueError as exc:
                erreur = str(exc)

    if erreur:
        st.error(erreur)
    elif resultat is None:
        st.info("Importez un PDF (ou collez un texte) : les résultats s'afficheront ici.")
    else:
        f = resultat["features"]
        st.subheader(f"Résultat — {nom_doc}")
        ecart = resultat["temps_min"] / max(resultat["temps_naif_min"], 1e-9) - 1
        c1, c2, c3, c4 = st.columns(4)
        c1.markdown(carte("Temps de lecture estimé", fmt_duree(resultat["temps_min"]),
                          f"modèle : {modele_nom}"), unsafe_allow_html=True)
        c2.markdown(carte("Vitesse effective", f"{resultat['mots_par_min']:.0f}",
                          "mots / minute"), unsafe_allow_html=True)
        c3.markdown(carte("Complexité", badge(resultat["niveau"]),
                          "d'après la vitesse effective"), unsafe_allow_html=True)
        c4.markdown(carte("Formule classique", fmt_duree(resultat["temps_naif_min"]),
                          f"{el.WPM_REFERENCE} mots/min · écart {ecart:+.0%}"), unsafe_allow_html=True)

        for a in resultat.get("avertissements", []):
            st.warning(a)

        st.write("")
        g1, g2 = st.columns([1, 1])
        with g1:
            st.markdown("**Caractéristiques extraites**")
            lmp = f["longueur_moy_phrases"]
            tab = pd.DataFrame({
                "Caractéristique": ["Nombre de mots", "Longueur moyenne des phrases",
                                    "Densité de mots techniques", "Nombre de pages"],
                "Valeur": [f"{f['nb_mots']:.0f}",
                           "non fiable" if pd.isna(lmp) else f"{lmp:.1f} mots",
                           f"{f['densite_mots_techniques']:.1%}",
                           "—" if pd.isna(f["nb_pages"]) else f"{f['nb_pages']:.0f}"]})
            st.dataframe(tab, hide_index=True)
            st.caption(f"{resultat['nb_extraits']} extrait(s) analysé(s) puis additionnés.")
        with g2:
            st.markdown("**Modèle vs formule classique (minutes)**")
            st.bar_chart(pd.DataFrame({"minutes": [resultat["temps_min"], resultat["temps_naif_min"]]},
                                      index=[f"Modèle ({modele_nom})", "Formule classique"]),
                         horizontal=True)
            if abs(ecart) > 0.25:
                sens = "plus long" if ecart > 0 else "plus court"
                st.caption(f"Le modèle prévoit un temps {abs(ecart):.0%} {sens} que la formule : "
                           "le texte est plus " + ("dense" if ecart > 0 else "fluide") + " que la moyenne.")

with tab_cmp:
    st.subheader("Précision, temps et consommation")
    r = etat["res"]
    src = "fichier réel" if etat["reel"] else "synthétique"
    st.caption(f"Jeu {src} : {etat['n_train']} lignes d'entraînement / {etat['n_test']} de test, "
               f"découpés par document (aucune fuite).")
    st.dataframe(
        r.rename(columns={"modele": "Modèle", "mae_cv": "MAE (CV, min)", "mae_test": "MAE test (min)",
                          "rmse_test": "RMSE test", "mape_test_pct": "Err. relative (%)",
                          "fit_ms": "fit (ms)", "predict_ms": "predict (ms)", "cpu_ms": "CPU (ms)",
                          "mem_ko": "Mémoire (Ko)"}).round(3),
        hide_index=True)
    a, b = st.columns(2)
    a.markdown("**Erreur moyenne (MAE test, minutes)** — plus bas = mieux")
    a.bar_chart(r.set_index("modele")["mae_test"])
    b.markdown("**Temps d'apprentissage (ms)**")
    b.bar_chart(r.set_index("modele")["fit_ms"])

with tab_dec:
    st.subheader("Pourquoi ce modèle ?")
    st.markdown(f"**Modèle retenu : `{choix}`**")
    for ligne in explication.split("\n"):
        st.markdown(f"- {ligne}")
    st.markdown("**Pénalités détaillées** (0 = idéal, 1 = pire ; `inf` = écarté)")
    st.dataframe(scores.round(3))
    st.markdown("**Sensibilité aux priorités**")
    st.table(pd.DataFrame({"Profil": list(el.PROFILS),
                           "Modèle retenu": [el.decider_modele(res, w, verbose=False)[0]
                                             for w in el.PROFILS.values()]}))

with tab_lim:
    st.subheader("À savoir avant de se fier au résultat")
    st.markdown(
        """
- **PDF scanné** : pas de texte à extraire, il faut un OCR au préalable.
- **Mise en page** : colonnes multiples, tableaux, légendes et formules peuvent fausser le décompte.
- **Paragraphes** : la plupart des PDF n'en contiennent pas de vrais, la structure est sous-estimée.
- **Détection technique** : lexique incomplet + heuristique sur les mots longs (faux positifs possibles).
- **Textes très courts** (< 60 mots) : estimation peu fiable.
- **Données synthétiques** : l'entraînement par défaut est simulé. Pour une estimation fidèle,
  fournissez un CSV avec de vrais temps de lecture (barre latérale).
- Le temps est celui d'une **lecture linéaire** de tout le texte extrait (bibliographie comprise).
"""
    )
