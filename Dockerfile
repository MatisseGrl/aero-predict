# Image de l'API Aero Predict (FastAPI) : meme chaine de prediction que l'application, derriere des adresses web.
#
# Construire :  docker build -t aero-predict-api .
# Lancer     :  docker run -p 7860:7860 aero-predict-api      puis http://localhost:7860/sante et /docs
#
# Le port 7860 est celui des Spaces Hugging Face (SDK « docker »). Mode « origine connue » : l'API sert l'ensemble de
# 5 LSTM et le CNN 1D (poids versionnes dans models/04h/), plus XGBoost, LightGBM et la reference naive
# (models/<SOUS_JEU>__<modele>.joblib, 1,4 Mo en tout, versionnes ; le choix de leurs features est lu dans la copie
# models/origine_connue/ quand sorties/ est absent, comme ici). Seul le Random Forest (models/*__random_forest.joblib,
# 241 Mo, non versionne) n'est PAS dans l'image (voir .dockerignore). Les modeles « sans origine » (models/sans_origine/,
# versionnes) servent quand le premier vol du moteur n'est pas connu. GET /sante liste les modeles reellement presents.
FROM python:3.13-slim

# Commit affiche par GET /sante (l'image n'a pas de dossier .git) : docker build --build-arg COMMIT=$(git rev-parse --short HEAD) .
ARG COMMIT=inconnu
ENV AERO_PREDICT_COMMIT=${COMMIT} \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# Bibliotheques systeme : XGBoost et LightGBM ont besoin de la bibliotheque OpenMP (libgomp)
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Utilisateur non root (uid 1000, comme sur les Spaces Hugging Face)
RUN useradd --create-home --uid 1000 aero
WORKDIR /app

# Les versions figees d'abord : cette couche n'est refaite que si requirements-lock.txt change.
# PyTorch vient de l'index CPU (comme .github/workflows/tests.yml) : pas de GPU, image beaucoup plus petite.
COPY requirements-lock.txt .
RUN pip install --upgrade pip \
    && pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-lock.txt

# Le depot, sans ce que .dockerignore exclut ; sorties/journal est cree a part (le journal du serveur y ecrit)
COPY --chown=aero:aero . .
RUN mkdir -p sorties/journal && chown -R aero:aero sorties
USER aero

# Port d'ecoute : PORT s'il est defini par l'hebergeur (Azure Container Apps, Cloud Run...), sinon 7860
ENV PORT=7860
# Toute image deployee est en environnement « production » : la supervision (journal, alertes) reste FERMEE tant qu'une
# cle d'au moins 16 caracteres n'est pas donnee (AERO_PREDICT_CLE_SUPERVISION). Un uvicorn lance a la main hors de
# l'image reste en « local » (ouvert). Pour la demonstration locale de l'image : docker run -e AERO_PREDICT_ENVIRONNEMENT=local ...
ENV AERO_PREDICT_ENVIRONNEMENT=production
EXPOSE 7860

# Sonde : GET /sante doit repondre 200 (python est la, curl n'est pas dans l'image slim), sur le meme port que le
# serveur. Le premier appel de prediction charge les modeles ; /sante, lui, n'en charge aucun et repond tout de suite.
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + (os.environ.get('PORT') or '7860') + '/sante', timeout=4)" || exit 1

# Forme « shell » (sh -c) pour que ${PORT} soit lu au demarrage ; « exec » garde uvicorn comme processus principal
# (il recoit SIGTERM). --proxy-headers : derriere le proxy de l'hebergeur, l'adresse du client vient de X-Forwarded-For,
# mais seulement pour les adresses de FORWARDED_ALLOW_IPS (127.0.0.1 par defaut : rien ne change hors deploiement).
CMD exec uvicorn api.principal:app --host 0.0.0.0 --port ${PORT:-7860} --proxy-headers
