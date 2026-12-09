# Déploiement de l'API Aero Predict

Ce document explique comment lancer le produit en une commande, puis comment le mettre en ligne sur un Space
Hugging Face (Docker). **Rien n'est publié à ce jour : aucun compte n'est connecté sur la machine de travail, et
l'image n'a pas été construite localement (le moteur Docker n'y tournait pas).** Sa première construction se fera
dans le job « image » de `.github/workflows/tests.yml`, à la prochaine pull request ou au prochain push sur `main`
(le workflow ne se déclenche pas sur un push de branche sans pull request).

## Ce que contient l'image

| Contenu | Dans l'image ? | Conséquence |
|---|---|---|
| Code (`api/`, `src/`, `app/`), données C-MAPSS (`data/`), chiffres de test (`docs/resultats/`) | oui | |
| Poids des réseaux (`models/04h/*.pt`, versionnés) | oui | mode « origine connue » : LSTM (ensemble de 5) et CNN 1D |
| Modèles sans origine (`models/sans_origine/*.joblib`, 1,5 Mo, à versionner) | oui | mode « sans origine » : XGBoost et LightGBM. **À commiter dans le même commit que ce lot** : ils ne sont pas encore suivis par git, et sans eux le job « image » échoue (`/sante` « degrade », 503) |
| Modèles à arbres « origine connue » (`models/*.joblib`, 231 Mo, non versionnés) | **non** | Random Forest, XGBoost, LightGBM et référence naïve de ce mode sont absents |
| `sorties/` (prédictions préparées, journal) | non (le journal est recréé vide) | les pages de l'interface qui lisent `sorties/` disent ce qui manque |

`GET /sante` liste les modèles réellement présents, par mode et par sous-jeu : dans l'image, la liste « origine_connue »
ne contient que `lstm` et `cnn1d`. Le mode par défaut de l'API est « sans origine » (le premier vol du moteur n'est pas
connu) ; il n'a besoin d'aucun fichier hors dépôt.

## Lancer en local

```bash
docker compose up --build        # API sur http://localhost:7860 (/sante, /docs), interface sur http://localhost:8501
# ou l'API seule :
docker build -t aero-predict-api --build-arg COMMIT=$(git rev-parse --short HEAD) .
docker run -p 7860:7860 aero-predict-api
```

Sans Docker : `uvicorn api.principal:app --port 8000`. Pour vérifier de bout en bout (lance l'API, fait les appels,
l'arrête) : `python scripts/verifier_api.py` ; pour un service déjà lancé : `python scripts/verifier_api.py --url <adresse>`.
Le script sort avec le code 1 si une réponse n'est pas un 200 ou si une RUL n'est pas finie.

## Mettre l'API en ligne sur Hugging Face Spaces

Ce que l'équipe doit décider avant (aucun de ces choix n'est fait) :

1. **le compte** qui héberge le Space (personnel d'un membre, ou une organisation créée pour le projet) ;
2. **le nom du Space** (il fait partie de l'adresse : `https://<compte>-<nom>.hf.space`) ;
3. **public ou privé** : un Space public expose l'API à n'importe qui (pas d'authentification ni de limitation de débit,
   voir les limites) ; un Space privé n'est accessible qu'avec un jeton, ce qui complique la démonstration ;
4. **la licence** de la fiche (le dépôt n'a pas de fichier LICENSE : `deploiement/huggingface/README.md` met `license: other`).

Étapes, à faire par un membre de l'équipe connecté à son compte (ni compte ni publication n'ont été créés ici).
On ne pousse **pas** le dépôt entier : Hugging Face refuse en `git push` ordinaire les fichiers binaires hors LFS/Xet
(le dépôt contient 28 PNG et PDF inutiles à l'API). On prépare un dossier propre avec seulement les fichiers utiles, puis
on l'envoie avec la commande `hf upload`, qui transfère les binaires par Xet.

1. Créer le Space : <https://huggingface.co/new-space>, SDK **Docker**, matériel « CPU basic » (gratuit).
2. S'authentifier avec un jeton d'accès **en écriture** (Réglages du compte Hugging Face, « Access Tokens ») :
   ```bash
   pip install -U "huggingface_hub[hf_xet]"
   hf auth login        # coller le jeton d'écriture
   ```
3. Préparer le dossier à envoyer, depuis la racine du dépôt du projet (une fois le lot commité) :
   ```bash
   mkdir ../space_envoi
   cp Dockerfile .dockerignore requirements-lock.txt ../space_envoi/
   cp deploiement/huggingface/README.md ../space_envoi/README.md     # la fiche (sdk docker, app_port 7860)
   cp -R api src app scripts ../space_envoi/
   mkdir ../space_envoi/data ../space_envoi/docs ../space_envoi/models
   cp data/*.txt ../space_envoi/data/                               # sans le PDF de data/
   cp -R docs/resultats ../space_envoi/docs/
   cp -R models/04h models/sans_origine ../space_envoi/models/
   ```
   `data/train_FD004.txt` pèse 10 350 705 octets (9,87 Mio), soit juste sous 10 Mio ; `hf upload` envoie les gros
   fichiers par Xet, ce qui évite la question de la limite (non testé ici, aucun compte).
4. Envoyer : `hf upload <compte>/<nom> ../space_envoi . --repo-type space` ; la construction démarre (plusieurs
   minutes, PyTorch est le gros paquet).
5. Vérifier : `https://<compte>-<nom>.hf.space/sante` doit rendre `"statut": "ok"` avec les modèles listés, `/docs` la
   documentation interactive ; puis `python scripts/verifier_api.py --url https://<compte>-<nom>.hf.space`.
6. Brancher l'interface sur l'API en ligne : lancer Streamlit avec `AERO_PREDICT_API_URL=https://<compte>-<nom>.hf.space`.

Variante par `git` (non testée) : `git lfs install` **avant** de cloner `https://huggingface.co/spaces/<compte>/<nom>`,
copier le même dossier propre, puis `git lfs track "*.png" "*.pdf"` avant le premier `git add`. À la demande de mot de
passe du `git push`, donner le jeton d'accès en écriture, pas le mot de passe du compte.

La fiche du Space est contrôlée par `python scripts/verifier_api.py` : `short_description` doit faire 60 caractères au
plus (limite constatée sur Hugging Face, absente de la page de référence officielle).

## Limites connues

- Pas d'authentification, pas de limitation de débit, pas de CORS configuré : à traiter avant d'ouvrir l'API à un public.
- Un Space gratuit s'endort après une période d'inactivité (premier appel lent au réveil) ; le disque n'est pas
  persistant : le journal du serveur (`sorties/journal/`) est perdu à chaque redémarrage.
- Le commit affiché par `/sante` vient de l'argument de construction `COMMIT` (ou de la variable `AERO_PREDICT_COMMIT`) :
  sans lui, `/sante` annonce « inconnu ».
- La mention de l'absence des modèles à arbres « origine connue » est dans cette page, dans le `Dockerfile` et dans la
  fiche du Space ; `/sante` la montre par la liste des modèles, il n'a pas de champ de texte dédié (le code de l'API
  n'a pas été modifié par ce lot).
