# Déploiement et exploitation

Le site [Aero Predict](https://aero-predict-blush.vercel.app/) est publié sur Vercel. Les requêtes du même domaine à `/api/` sont transmises à FastAPI sur Azure Container Apps. [La route de santé](https://aero-predict-blush.vercel.app/api/health) indique la version de l’API, le stockage et l’identifiant du processus. Le site et l’API sont livrés séparément, **l’API d’abord** : la nouvelle interface appelle des routes (`/api/fleet/advance`, `/api/fleet/rewind`, `/api/engines/measures`, `/api/engines/{key}/repair`, `/api/example-measures`) absentes de l’ancienne API. Déployer et vérifier l’image API (`/api/health`, puis `POST /api/fleet/advance` sur un compte de test), puis publier `dist/` sur Vercel. Pousser sur GitHub ne déploie pas cette version automatiquement.

## Interface

Commencer par [reconstruire la page](../README.md#où-modifier-lapplication) à partir des sources, puis préparer les deux fichiers publics depuis le dossier `plateforme/`.

```sh
mkdir -p dist
cp web/index.html deploiement/vercel.json dist/
```

Le projet Vercel est `aero-predict`. Déployer uniquement le contenu de `dist/`. Le fichier [vercel.json](vercel.json) contient le routage, la commande de vérification et les en-têtes de cache. Vérifier l’origine autorisée par le serveur si le domaine change.

## Service Azure

Le service `aero-predict-v4` utilise une image Linux amd64 dans le registre privé de l’équipe, sur le port 7860. Le [Dockerfile](../Dockerfile) reprend l’environnement de calcul du projet. Les personnes qui doivent reconstruire l’image ont besoin de l’accès au registre. Pour les modifications et les tests en local, utiliser le lanceur ou Python.

Le service démarre en mode cloud. La configuration est fournie à l’exécution par Azure.

| Variable | Usage |
|---|---|
| `AP_CLOUD` | `1` en ligne |
| `AP_AZURE_HOST` | Nom d’hôte du service API |
| `AP_PUBLIC_ORIGINS` | Origines HTTPS acceptées, séparées par une virgule |
| `AP_BLOB_URL` | URL du blob SQLite privé, sans clé ni signature |
| `AZURE_CLIENT_ID` | Identité managée autorisée sur le conteneur de données |

Conserver le blob et l’identité managée lors d’un changement d’image. Ne pas initialiser une nouvelle base sur le service existant. Le démarrage refuse un blob SQLite sans table `accounts`.

### Migration du schéma et retour arrière

Au premier démarrage, la nouvelle image ajoute au blob les tables `revisions` et `flight_days` (migration additive, sans perte) et le publie. L’ancienne image exige un schéma identique au sien : elle refuse ce blob (503 « Base indisponible ») et une ancienne révision encore active pendant la bascule répond aussi en 503. Donc :

1. Avant de changer d’image, copier le blob de production (`az storage blob snapshot` ou `az storage blob copy` vers une copie horodatée).
2. Passer le service en mode révision unique (ou désactiver l’ancienne révision dès que la nouvelle est saine).
3. Retour arrière : restaurer la copie du blob, puis redéployer l’ancienne image. Sans copie, supprimer les tables `revisions` et `flight_days` du blob avant de revenir à l’ancienne image.

Les comptes existants gardent leurs vols simulés : au retour dans le temps, les vols sans jour enregistré sont conservés au premier jour de la flotte. Les sessions, fichiers d’origine, comptes et relevés n’entrent jamais dans l’image ni dans le dépôt.

Chaque transaction vérifie la version distante. Une écriture n’est confirmée qu’après dépôt de l’instantané SQLite avec contrôle de concurrence par ETag. Une modification concurrente incompatible provoque un conflit HTTP 409. Une erreur de stockage entraîne une indisponibilité explicite. À chaque écriture, le contenu de la base entière est transmis. Cette solution est dimensionnée pour la démonstration et un faible trafic. Un service multi-utilisateur à fort débit nécessiterait de réévaluer le choix de la base de données.

## Vérification de bout en bout

Les tests de `../tests/` vérifient la logique localement. Les deux scripts de `../qa/` exercent le service et le navigateur sur une instance de recette autorisée. Ils créent des comptes de test et préservent les secrets de session sous `qa/.local/`, exclu de Git. Ils utilisent Python avec httpx et Playwright ainsi que Google Chrome. Les lancer depuis le dossier `plateforme/` avec `ORIGINE` définie pour le site à tester.

```sh
python3 qa/recette.py before "$ORIGINE"
python3 qa/navigateur.py before "$ORIGINE"
```

Après un arrêt et un redémarrage coordonnés du service Azure de recette, vérifier la reprise avec le même dossier local et la même origine.

```sh
python3 qa/recette.py after "$ORIGINE"
python3 qa/navigateur.py after "$ORIGINE"
```

Le contrôle compare les données des comptes et le CSV restitué, vérifie l’isolation des comptes et la reprise de session, puis parcourt le site sur ordinateur et mobile. En mode cloud, la seconde étape exige un changement d’identifiant de démarrage. Ne pas utiliser les tests de navigateur du dossier `tests/` contre la production, car ils modifient les démos.
