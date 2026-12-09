---
title: Aero Predict API
emoji: ✈️
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
license: other
pinned: false
short_description: Durée de vie restante (RUL) de moteurs d'avion
---

# Aero Predict : API d'estimation de la RUL

API (FastAPI) qui estime la durée de vie restante (RUL, en cycles) d'un moteur d'avion à partir de ses mesures de
capteurs (données NASA C-MAPSS). Projet de l'équipe ECE ING4, #PPE27-P-3462.

- `GET /sante` : état du service et modèles réellement présents ;
- `GET /docs` : documentation interactive, avec un exemple de corps qui marche ;
- `POST /predire` et `POST /predire/fichier` : estimation, avec ou sans connaissance du premier vol du moteur
  (`origine_connue` faux par défaut : le fichier peut commencer à n'importe quel cycle).

Cette image ne contient pas les modèles à arbres « origine connue » (non versionnés) : en mode `origine_connue`, elle
sert l'ensemble de 5 LSTM ; le mode sans origine utilise ses propres modèles, versionnés.
Code et documentation : dépôt du projet, `docs/deploiement.md`.
