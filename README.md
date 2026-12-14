# Estimateur de temps de lecture

Après avoir cloné le projet, ouvrez un terminal à la racine du dossier. Créez et activez un environnement virtuel :

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Sous Windows PowerShell, utilisez plutôt `py -m venv .venv`, puis `.venv\Scripts\Activate.ps1`.

Installez les dépendances et lancez l’application Streamlit :

```bash
python -m pip install streamlit numpy pandas scikit-learn pypdf
python -m streamlit run Projet_app_streamlit.py
```

L’application s’ouvre dans le navigateur à l’adresse http://localhost:8501.
