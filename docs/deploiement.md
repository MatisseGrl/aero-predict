# Déploiement de l'API Aero Predict

Ce document explique comment lancer le produit en une commande, et où se trouvent les scripts de mise en ligne
(API sur Azure, interface sur Vercel).
**Rien n'est encore en ligne (2026-12-09) ; hébergement décidé : Azure et Vercel.** La création du Space sur le compte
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

## Mise en ligne : API sur Azure, interface sur Vercel

Décision de Benjamin le 2026-12-09 (le Space Hugging Face a été refusé sans abonnement PRO). API : [`deploiement/azure/deployer_container_apps.sh`](../deploiement/azure/deployer_container_apps.sh) (image Docker de ce dépôt sur Azure Container Apps). Interface : [`api/interface/vercel.json`](../api/interface/vercel.json) et [`api/interface/construire_config_vercel.sh`](../api/interface/construire_config_vercel.sh). Rien n'est encore déployé.

## Limites connues

- Pas d'authentification, pas de limitation de débit, pas de CORS configuré : à traiter avant d'ouvrir l'API à un public.
- Un Space gratuit (si l'hébergeur en offre un) s'endort après une période d'inactivité (premier appel lent au réveil) ; le disque n'est pas
  persistant : le journal du serveur (`sorties/journal/`) est perdu à chaque redémarrage.
- Le commit affiché par `/sante` vient de l'argument de construction `COMMIT` (ou de la variable `AERO_PREDICT_COMMIT`) :
  sans lui, `/sante` annonce « inconnu ».
- La mention de l'absence des modèles à arbres « origine connue » est dans cette page, dans le `Dockerfile` et dans la
  fiche du Space ; `/sante` la montre par la liste des modèles et, depuis le lot 10, par une remarque (champ « remarques »)
  qui commence par « modèles à arbres « origine connue » absents de ce déploiement » ; le statut reste « ok » dans ce cas.
