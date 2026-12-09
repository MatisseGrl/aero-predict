# Déploiement de l'API Aero Predict

Ce document explique comment lancer le produit en une commande, puis comment le mettre en ligne sur un Space
Hugging Face (Docker), puis ce qui reste possible sans ce Space (section « Hébergement sans Space Hugging Face »).
**Rien n'est en ligne à la date de rédaction (2026-12-09) : non mise en ligne, hébergement à décider.** La création du Space sur le compte
de Benjamin a été refusée le 2026-12-09 : les Spaces Docker demandent un abonnement PRO ([STATUS](STATUS.md), entrée du
2026-12-09). L'hébergeur reste à décider. L'image n'a jamais été construite sur la machine de l'équipe (le moteur Docker
n'y tournait pas) ; elle l'a été sous Linux par le job « image » de `.github/workflows/tests.yml` : `scripts/verifier_api.py`
l'interroge dans les trois modes. Dernier run terminé, relu le 2026-12-09 : 48310617517 (tête cdc2b7f, qui contient 22ee9cd), 3 jobs verts ; job « tests » :
443 réussis, 93 sautés (536 tests), aucun échec attendu. Les runs antérieurs (48198673518 sur 3623b40, 48201405097 sur 10ea5fc,
48224302337 sur c20998b, 48231082961 sur 72c0f27, 48247747051 sur 2457ce4, 48255399564 sur ee91f5e : 422 réussis, 93 sautés) sont des étapes datées. `docker compose up` n'a jamais été lancé.

## Ce que contient l'image

| Contenu | Dans l'image ? | Conséquence |
|---|---|---|
| Code (`api/`, `src/`, `app/`), données C-MAPSS (`data/`), chiffres de test (`docs/resultats/`) | oui | |
| Poids des réseaux (`models/04h/*.pt`, versionnés) | oui | mode « origine connue » : LSTM (ensemble de 5) et CNN 1D |
| Modèles sans origine (`models/sans_origine/*.joblib`, 8 fichiers, 12,8 Mo au total, de 0,55 Mo (FD004, LightGBM) à 2,97 Mo (FD002, XGBoost), versionnés ; réécrits au lot 12, commit e310e37, mêmes chiffres de test) | oui | mode « sans origine » : XGBoost et LightGBM. Sans eux, le job « image » échouerait (`/sante` « degrade », 503) |
| Modèles à arbres « origine connue » (`models/*.joblib`, 231 Mo, non versionnés) | **non** | Random Forest, XGBoost, LightGBM et référence naïve de ce mode sont absents |
| `sorties/` (prédictions préparées, journal) | non (le journal est recréé vide) | les pages de l'interface qui lisent `sorties/` disent ce qui manque |

`GET /sante` liste les modèles réellement présents, par mode et par sous-jeu : dans l'image, la liste « origine_connue »
ne contient que `lstm` et `cnn1d`. Le mode par défaut de l'API est « sans origine » (le premier vol du moteur n'est pas
connu) ; il n'a besoin d'aucun fichier hors dépôt.

**Ce que l'API dit d'un modèle indisponible (lot 10).** Un modèle illisible ou manquant est retiré de la réponse, et un
avertissement le nomme (sans chemin). `/sante` renvoie les champs « remarques » et « illisibles ». Il passe à « degrade »
si un modèle présent est illisible ou si un modèle sans origine manque. L'absence des arbres « origine connue » ne le fait
pas passer à « degrade » : le statut reste « ok » et une remarque dit « modèles à arbres « origine connue » absents de ce
déploiement ». Les réponses du mode sans origine portent un champ « fiabilite » : « peu fiable » sous 54 vols observés.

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

## Latence mesurée (hors Docker, hors réseau)

Mesure du 2026-12-09 par `python scripts/mesurer_performances.py --api` (code au commit 2457ce4) : un processus uvicorn, un client sur 127.0.0.1, 240 appels par cas après 10 de chauffe, charge de la machine 5,6 à 6,5. 95e centile : 68,4 ms pour `/predire` avec l'origine connue (moteur de 31 cycles ; 48,5 ms pour un moteur de 303 cycles), 11,3 et 18,8 ms en mode « sans origine » (mêmes moteurs ; modèles de FD003, choisis par la détection « auto »), 59,4 ms pour `/predire/fichier`, 35,5 ms pour `/sante` ; démarrage : 7,0 s jusqu'à la première réponse de `/sante`. Donné pour information face à EX-23 (200 ms), qui mesure une prédiction par modèle et non un appel HTTP complet. **Non mesuré** : l'image Docker, un vrai réseau (TLS, répartiteur), des clients simultanés (le serveur calcule sous un verrou), les moteurs de FD002 à FD004, la latence par modèle (préparation + modèle) des modèles « sans origine ». Un hébergeur à 512 Mo ou un Space qui s'endort ajouteraient leurs propres temps. Valeurs et données brutes : [`resultats/mesures/`](resultats/mesures/README.md), section « Latence HTTP de l'API ».

## Mettre l'API en ligne sur Hugging Face Spaces

Ce que l'équipe doit décider avant (l'hébergeur n'est pas décidé ; la création du Space sur le compte de Benjamin a été
refusée le 2026-12-09, voir l'en-tête) :

1. **le compte** qui héberge le Space (personnel d'un membre, ou une organisation créée pour le projet) ;
2. **le nom du Space** (il fait partie de l'adresse : `https://<compte>-<nom>.hf.space`) ;
3. **public ou privé** : un Space public expose l'API à n'importe qui (pas d'authentification ni de limitation de débit,
   voir les limites) ; un Space privé n'est accessible qu'avec un jeton, ce qui complique la démonstration ;
4. **la licence** de la fiche (le dépôt n'a pas de fichier LICENSE : `deploiement/huggingface/README.md` met `license: other`).

Étapes, à faire par un membre de l'équipe connecté à son compte, une fois l'hébergeur décidé (aucune n'a abouti : la création a été refusée).
On ne pousse **pas** le dépôt entier : Hugging Face refuse en `git push` ordinaire les fichiers binaires hors LFS/Xet
(41 fichiers PNG ou PDF sont suivis par git au commit 10ea5fc, inutiles à l'API ; le nombre augmente). On prépare un dossier propre avec seulement les fichiers utiles, puis
on l'envoie avec la commande `hf upload`, qui transfère les binaires par Xet.

1. Créer le Space : <https://huggingface.co/new-space>, SDK **Docker**. Le refus du 2026-12-09 indique qu'un abonnement PRO est requis ; le matériel et son coût ne sont pas vérifiés.
2. S'authentifier avec un jeton d'accès **en écriture** (Réglages du compte Hugging Face, « Access Tokens ») :
   ```bash
   pip install -U "huggingface_hub[hf_xet]"
   hf auth login        # coller le jeton d'écriture
   ```
3. Préparer le dossier à envoyer, depuis la racine du dépôt du projet :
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
   fichiers par Xet, ce qui évite la question de la limite (non testé : aucun Space n'a pu être créé).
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

## Hébergement sans Space Hugging Face

Options gratuites étudiées le 2026-12-09, aucune essayée ([ADR-0012](decisions/0012-api-modele-sans-origine-et-mise-en-ligne.md),
complément du 2026-12-09), à décider par l'équipe : un compte étudiant Azure (crédit sans carte bancaire, l'API complète) ;
Render ou Koyeb (512 Mo de mémoire : une API sans les réseaux de neurones) ; un tunnel Cloudflare depuis la machine de
démonstration (sans compte, adresse temporaire). Les étapes ci-dessus décrivent seulement le Space refusé.

## Limites connues

- Pas d'authentification, pas de limitation de débit, pas de CORS configuré : à traiter avant d'ouvrir l'API à un public.
- Un Space gratuit (si l'hébergeur en offre un) s'endort après une période d'inactivité (premier appel lent au réveil) ; le disque n'est pas
  persistant : le journal du serveur (`sorties/journal/`) est perdu à chaque redémarrage.
- Le commit affiché par `/sante` vient de l'argument de construction `COMMIT` (ou de la variable `AERO_PREDICT_COMMIT`) :
  sans lui, `/sante` annonce « inconnu ».
- La mention de l'absence des modèles à arbres « origine connue » est dans cette page, dans le `Dockerfile` et dans la
  fiche du Space ; `/sante` la montre par la liste des modèles et, depuis le lot 10, par une remarque (champ « remarques »)
  qui commence par « modèles à arbres « origine connue » absents de ce déploiement » ; le statut reste « ok » dans ce cas.
