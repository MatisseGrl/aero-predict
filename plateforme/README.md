# Aero Predict • Plateforme web

[Site en ligne](https://aero-predict-blush.vercel.app/) · [État de l’API](https://aero-predict-blush.vercel.app/api/health) · [Exemple CSV](examples/Moteurs-Aero-Predict.csv)

Ce dossier réunit les sources de la version V4 hébergée sur Vercel et Azure. Les notebooks, les scripts d’entraînement et l’application Streamlit historique restent à la racine du dépôt.

## Démarrer depuis un clone

Le site et son moteur 3D sont déjà compilés. Pour exécuter l’application, lancez le service depuis le dossier `plateforme`. Ouvrez ensuite [le site local](http://127.0.0.1:18765/). Le navigateur appelle l’API sur la même origine. Il ne faut donc pas ouvrir le fichier HTML seul.

### macOS

Double-cliquez sur **Lancer.command** ou utilisez les commandes suivantes à la racine du dépôt.

```sh
cd plateforme
./Lancer.command
```

Prérequis : Mac Apple Silicon sous macOS 14 ou plus (PyTorch n’est publié que pour cette cible sur Mac), uv ou Python 3.13, une connexion Internet au premier lancement, et environ 2 Go d’espace disque (dépôt cloné : 0,4 Go ; environnement Python de recherche réutilisé par le lanceur : 1,3 Go, mesurés le 16/12 sur macOS Apple Silicon ; un environnement neuf de la plateforme n’a pas été mesuré). Clonez le dépôt hors d’un dossier synchronisé (iCloud, Dropbox) : la synchronisation crée des copies « fichier 2 » et bloque des fichiers non téléchargés.

Le lanceur cherche Python 3.13 dans un environnement existant, puis utilise uv ou Python 3.13 pour installer les dépendances si nécessaire. Sur Mac, il fait utiliser le même OpenMP par PyTorch et XGBoost. Gardez le Terminal ouvert. Pour arrêter le service, utilisez Ctrl+C.

### Linux et Windows

Avec Python 3.13, créez un environnement virtuel. Sur Linux, XGBoost utilise aussi la bibliothèque système OpenMP, fournie notamment par le paquet `libgomp1` sous Ubuntu.

```sh
cd plateforme
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m uvicorn server.main:app --host 127.0.0.1 --port 18765
```

Sous Windows, dans PowerShell, utilisez les commandes suivantes à la racine du dépôt.

```powershell
Set-Location plateforme
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn server.main:app --host 127.0.0.1 --port 18765
```

## Où modifier l’application

| Sujet | Sources |
|---|---|
| Mission, équipe, R&D, cas et démos | [public.html](web/public.html), [public.css](web/public.css), [actions.js](web/actions.js) |
| Navigation et accès à l’API | [common.js](web/common.js) |
| Vue d’ensemble (globe), flotte, comptes, alertes et finances | [enterprise.js](web/enterprise.js), [enterprise.css](web/enterprise.css), [operations.css](web/operations.css) |
| Modèle 3D, globe de la Vue d’ensemble, matériaux, commandes et rendu de secours | [web/engine](web/engine/) |
| Routes FastAPI, formulaires, sessions | [main.py](server/main.py), [forms.py](server/forms.py), [storage.py](server/storage.py) |
| Moteurs, simulations, appareils et planning | [fleet.py](server/fleet.py) |
| Préparation, cinq LSTM, SHAP et lecture du CSV | [ml.py](server/ml.py), [provenance des modèles](server/apmodel/README.md) |
| Base de données et persistance Azure | [schema.sql](server/schema.sql), [blob.py](server/blob.py) |
| Livraison Vercel et Azure | [Routage](deploiement/vercel.json), [Dockerfile](Dockerfile), [guide de déploiement](deploiement/README.md) |

Après une modification du navigateur, reconstruisez le HTML avec les commandes ci-dessous. Le dossier [web](web/LISEZ-MOI.md) détaille les contrôles d’interface. Les fichiers `index.html` et `engine.bundle.js` sont produits par la compilation. Modifiez leurs sources et joignez le résultat reconstruit au commit.

```sh
cd plateforme/web
npm ci
npm ci --prefix engine
npm run 3d
npm run build
```

## Scénarios reproductibles

Dans **Espace client**, SkyWay Airlines et AeroLease ouvrent les comptes partagés de démonstration. La version locale initialise les exemples à la première connexion et stocke les changements dans `var/aero.sqlite3`. Créez un compte personnel pour travailler sur une flotte privée. Une copie locale n’écrit pas dans la base de production.

1. Dans **Moteurs → Ajouter un moteur**, achetez un moteur neuf à zéro vol, créez un moteur en service, saisissez ses mesures à la main (**Remplir avec un exemple** pré-remplit la grille) ou importez le CSV d’exemple.
2. Le fichier contient 574 relevés et trois moteurs. Affectez AP-301 et AP-302 à un A320neo. AP-303 est un CFM56-7B qui doit rester libre pour un autre appareil compatible.
3. Dans **Vue d’ensemble**, cliquez sur **Jour suivant**. Un jour vaut un aller-retour, soit deux vols : les deux compteurs passent de 281 et 94 à 283 et 96, et les deux séries sont calculées et enregistrées dans la même transaction. **Jour précédent** et **Revenir au** retirent ces vols.
4. Le parcours SkyWay illustre le contrôle Paris–Atlanta. Le signal S11 explique une contribution à XGBoost. La plateforme n’agit sur aucun avion et ne transmet aucune commande réelle.

Les types de moteurs commerciaux illustrent les simulations de la NASA. Les affectations et les prix sont fictifs. L’application recalcule les prévisions sans donner au modèle la durée réelle avant panne. Les vols simulés rejouent la trajectoire d’un moteur d’entraînement NASA : un moteur de démonstration s’immobilise quand cette trajectoire se termine, ce qui correspond à la fin de vie réelle du jeu et rend les estimations plutôt optimistes.

## Vérifier sa contribution

Depuis `plateforme/`, lancez les tests avec l’environnement qui exécute le service. Sur macOS, si vous avez utilisé l’environnement à la racine du dépôt, remplacez `.venv` par `../.venv`.

```sh
TORCH_LIB=$(.venv/bin/python -c 'import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec("torch").origin).parent / "lib")')
DYLD_LIBRARY_PATH="$TORCH_LIB" OMP_NUM_THREADS=1 .venv/bin/python -B -m pytest -p no:cacheprovider -q tests
```

Les tests Python utilisent des bases temporaires. Pour la recette navigateur, utilisez aussi une base dédiée avec `AP_DB` et le port 8766. Les scripts modifient les données de démonstration. Les tests de persistance sur une véritable instance sont séparés dans [qa](qa/).

Les bases, CSV de clients, cookies, fichiers d’environnement et identifiants de test privés doivent rester hors du dépôt. Les seuls relevés versionnés sont les données de référence nécessaires aux simulations et l’exemple partagé.

## Reprendre la plateforme

Cette section complète le kit de transmission déposé le 11/12, écrit avant la refonte des 13 et 14/12.

**Rectificatif du kit déposé (document 313)** : le 313 décrit la chaîne de recherche (application Streamlit, API `api/`, interface `api/interface/`), en ligne depuis le 10/12. L’application à reprendre est désormais cette plateforme, avec sa propre API (`plateforme/server/`), mise en ligne après la refonte du 13/12, et des comptes utilisateurs. La branche citée par le 313 a été fusionnée dans `main` le 13/12 ; la version présentée le 17/12 est sur `phase-06/retour-jury-14-12` tant que la PR 37 n’est pas fusionnée.

**Limites connues**
- Les relevés viennent des simulations NASA C-MAPSS. Aucun moteur réel n’a été testé.
- Les modèles supposent un moteur suivi depuis son premier vol, avec des capteurs sains. Au-delà de 125 vols restants, la durée affichée est une borne basse.
- L’explication des capteurs (SHAP) porte sur XGBoost, pas sur les cinq LSTM qui donnent l’estimation.
- Le mode « sans origine » (suivi commencé en cours de vie) existe dans le prototype et l’API de recherche, pas dans cette plateforme.

**Précautions**
- En ligne, toute écriture doit venir d’une origine listée dans `AP_PUBLIC_ORIGINS`. Une adresse d’aperçu Vercel reçoit donc « Origine refusée » (403) tant qu’elle n’y est pas ajoutée.
- Le serveur limite chaque adresse à 30 requêtes par minute.
- Avant tout changement d’image, copier le blob de production : la migration du schéma est additive, mais l’ancienne image refuse le blob migré (voir [deploiement](deploiement/README.md)).
- Les comptes de démonstration (SkyWay, AeroLease) sont partagés : un import déjà fait y est refusé comme doublon.

**Évolutions recommandées, par priorité**
1. Valider les modèles sur les relevés de vrais moteurs, avec un exploitant.
2. Construire l’échange automatique des relevés avec un exploitant (aujourd’hui : import CSV et saisie dans l’interface).
3. Trancher, avec une raison écrite, les seuils d’alerte déjà calculés en validation pour chaque jeu de données : sur FD004, 33,5 vols porte le rappel de 48 à 51 moteurs sur 53.
4. Intégrer à la plateforme l’intervalle de la durée restante et le mode « sans origine ».
5. Rendre le modèle d’explication remplaçable : XGBoost est aujourd’hui câblé dans le serveur et l’interface.
