# Déploiement de l'API Aero Predict

Ce document explique comment lancer le produit en une commande, et où se trouvent les scripts de mise en ligne
(API sur Azure, interface sur Vercel).
**En ligne depuis le 2026-12-10** (commit `206e2c8`) : interface sur Vercel, <https://aero-predict-blush.vercel.app> ; API sur
Azure Container Apps (abonnement Azure for Students, région `spaincentral`, une réplique toujours allumée, 1 vCPU, 2 Gio),
<https://aero-predict-api.wonderfulrock-8c7e92c5.spaincentral.azurecontainerapps.io> (`/sante`, `/docs`, et l'interface aussi
sous `/interface/`). Détail, contrôles faits et limites : section « Mise en ligne » plus bas. Historique : le Space Hugging
Face prévu a été refusé le 2026-12-09 (les Spaces Docker demandent un abonnement PRO, [STATUS](STATUS.md)) ; jusqu'au
2026-12-10, rien n'était en ligne. Jusqu'au 2026-12-10, l'image n'avait jamais été construite sur la machine de l'équipe ; elle l'était sous Linux par le job « image » de `.github/workflows/tests.yml` : `scripts/verifier_api.py`
l'interroge dans les trois modes. Dernier run terminé, relu le 2026-12-09 : 48310617517 (tête cdc2b7f, qui contient 22ee9cd), 3 jobs verts ; job « tests » :
443 réussis, 93 sautés (536 tests), aucun échec attendu. Les runs antérieurs (48198673518 sur 3623b40, 48201405097 sur 10ea5fc,
48224302337 sur c20998b, 48231082961 sur 72c0f27, 48247747051 sur 2457ce4, 48255399564 sur ee91f5e : 422 réussis, 93 sautés) sont des étapes datées. `docker compose up` n'a jamais été lancé.

## Ce que contient l'image

| Contenu | Dans l'image ? | Conséquence |
|---|---|---|
| Code (`api/`, `src/`, `app/`), données C-MAPSS (`data/`), chiffres de test (`docs/resultats/`) | oui | |
| Poids des réseaux (`models/04h/*.pt`, versionnés) | oui | mode « origine connue » : LSTM (ensemble de 5) et CNN 1D |
| Modèles sans origine (`models/sans_origine/*.joblib`, 8 fichiers, 12,8 Mo au total, de 0,55 Mo (FD004, LightGBM) à 2,97 Mo (FD002, XGBoost), versionnés ; réécrits au lot 12, commit e310e37, mêmes chiffres de test) | oui | mode « sans origine » : XGBoost et LightGBM. Sans eux, le job « image » échouerait (`/sante` « degrade », 503) |
| XGBoost, LightGBM et référence naïve « origine connue » (`models/FD00X__*.joblib`, 12 fichiers, 1,4 Mo, versionnés depuis le 2026-12-10) et leur choix de variables (`models/origine_connue/05_arbres_choix_features.csv`, copie de secours lue quand `sorties/` est absent) | oui | mode « origine connue » : ces trois modèles répondent ; écart maximal entre la production et le Mac sur 4 moteurs (un par sous-jeu, deux modes) : 7,5e-6 cycle |
| Random Forest « origine connue » (`models/*__random_forest.joblib`, 241 Mo, non versionnés) | **non** | seul modèle absent ; `/sante` le dit dans « remarques », le statut reste « ok » |
| `sorties/` (prédictions préparées, journal) | non (le journal est recréé vide) | les pages de l'interface qui lisent `sorties/` disent ce qui manque |

`GET /sante` liste les modèles réellement présents, par mode et par sous-jeu : dans l'image, la liste « origine_connue »
contient `reference_naive`, `xgboost_phase3`, `lightgbm`, `lstm` et `cnn1d` (avant le 2026-12-10 : `lstm` et `cnn1d` seulement). Le mode par défaut de l'API est « sans origine » (le premier vol du moteur n'est pas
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

Décision de Benjamin le 2026-12-09 (le Space Hugging Face a été refusé sans abonnement PRO), réalisée le 2026-12-10.

**Ce qui tourne.** Groupe de ressources `aero-predict-rg` (`spaincentral`) : application `aero-predict-api` (image
`aero-predict-api:206e2c8`, 1 vCPU, 2 Gio, une réplique minimum et maximum), environnement `aero-predict-env`, registre
`caf6ffcdab03acr` (Basic), identité managée `aero-predict-api-tirage` (rôle AcrPull sur le registre). Variables : environnement
« production », origine CORS `https://aero-predict-blush.vercel.app` seulement, 600 appels par minute et par adresse, clé de
supervision en secret Azure (gardée hors dépôt, sur la machine de Benjamin). Projet Vercel `aero-predict` : fichiers de
`api/interface/` au commit `206e2c8`, `config.json` écrit à la construction par
[`construire_config_vercel.sh`](../api/interface/construire_config_vercel.sh) à partir de la variable `AERO_PREDICT_URL_API`.

**Comment c'est fait** ([`deploiement/azure/deployer_container_apps.sh`](../deploiement/azure/deployer_container_apps.sh)).
Le chemin par défaut du script (image construite dans Azure) a échoué : l'abonnement étudiant refuse ACR Tasks
(`TasksOperationsNotAllowed`). L'image a donc été construite sur la machine par Docker (linux/amd64, 907 Mo), vérifiée en
local par `scripts/verifier_api.py`, puis poussée dans le registre : c'est l'option `--docker-local`, ajoutée au script. Deux
autres refus de l'abonnement, dont l'environnement est créé en mode « Express » : l'identité « système » (remplacée par une
identité « utilisateur ») et la destination de journaux Log Analytics (environnement créé sans). Les commandes de cette
branche ont été lancées une à une ; le script entier, dans sa forme actuelle, n'a pas été relancé. Interface :
`vercel deploy --prod` depuis une copie de `api/interface/` du commit.

**Contrôles faits le 2026-12-10 sur les adresses publiques.** `python scripts/verifier_api.py --url <API> --securite
--origine-autorisee <interface>` : tous les contrôles passent (trois modes de prédiction, `/supervision/journal` 401 sans clé
et 200 avec, requête préliminaire CORS acceptée depuis l'interface et refusée depuis une autre origine). `/sante` : statut
« ok », commit `206e2c8`, 5 modèles « origine connue » et 2 « sans origine » sur chacun des 4 sous-jeux. Dans un navigateur,
sur l'adresse Vercel : un moteur tiré au hasard, rejeu complet, banc d'essai sur les 4 sous-jeux, historique (6 moteurs et
175 prédictions enregistrés par ces essais). Les 30 dernières lignes d'accès du conteneur portent une adresse publique :
la limitation de débit compte bien par client. L'intégration continue de la [PR 30](https://github.com/MatisseGrl/aero-predict/pull/30)
est verte sous Linux (tests, rejeu FD001, image).

**Coût et arrêt.** Une réplique toujours allumée et le registre consomment le crédit Azure for Students tant qu'ils
existent (ordre de grandeur annoncé à Benjamin avant le lancement : 2 à 3 dollars par jour ; non mesuré). Tout supprimer
après la soutenance : `az group delete --name aero-predict-rg`.

**Non fait.** Latence et charge non mesurées en ligne ; pas de nom de domaine propre ; pas de mise en ligne automatique à
chaque fusion (une nouvelle version demande de reconstruire et de pousser l'image à la main) ; `construire_config_vercel.sh`
et `vercel.json` sont servis par Vercel avec la page (ils ne contiennent aucun secret).

## Limites connues

- Lecture et prédiction ouvertes sans clé (aucune clé de consultation n'est configurée en ligne) ; supervision fermée par une clé ; limitation de débit et CORS configurés en ligne (voir « Mise en ligne »).
- Le disque du conteneur n'est pas persistant : la base SQLite et le journal du serveur (`sorties/journal/`) sont perdus à
  chaque redémarrage ou nouvelle version ([ADR-0014](decisions/0014-base-sqlite-modele-entite-relation.md)) ; l'onglet Historique l'affiche.
- Le commit affiché par `/sante` vient de l'argument de construction `COMMIT` (ou de la variable `AERO_PREDICT_COMMIT`) :
  sans lui, `/sante` annonce « inconnu ».
- L'absence du Random Forest « origine connue » est dite dans cette page, dans le `Dockerfile` et par `/sante` (liste des
  modèles et champ « remarques », une remarque par sous-jeu) ; le statut reste « ok » dans ce cas.
