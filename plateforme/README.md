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
