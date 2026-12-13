# Aero Predict · interface web

Ouvrez l’application depuis le serveur du projet. Le fichier `index.html` contient les écrans, les polices et les visualisations. L’interface récupère les moteurs et leurs analyses auprès de l’API de la même origine. Le calcul et l’enregistrement des données nécessitent ce serveur.

## Présentation

- Utilisez les flèches pour naviguer, **G** pour le sommaire et **Entrée** pour déclencher une démo publique.
- Dans **Espace client**, choisissez **SkyWay Airlines** ou **AeroLease** pour les exemples préparés. Ces comptes partagés conservent leurs changements. Pour restaurer le scénario d’origine, ouvrez **Mon compte** puis **Réinitialiser la démo**. La confirmation supprime les modifications de cette démo pour tous ses utilisateurs.
- Créez un compte personnel pour conserver une flotte distincte. Après déconnexion, revenez avec la même adresse et le même mot de passe.
- Dans **Moteurs**, ouvrez **Ajouter un moteur**. Le catalogue neuf se filtre par constructeur, modèle ou avion. Le parcours en service propose **Neuf** ou **Déjà en service** avec un nombre de vols, le jeu de données découle du modèle. L’onglet **Saisir les mesures à la main** (avec **Remplir avec un exemple**) crée un moteur à partir de ses relevés. Le parcours CSV fournit un exemple multi-moteur et permet de récupérer le fichier original.
- Pour affecter deux moteurs, ouvrez **Avions**. Choisissez deux moteurs libres du même modèle et de même catégorie de régime. Le Boeing du scénario Paris–Atlanta garde sa paire d’origine.
- Dans une fiche, faites pivoter le moteur et utilisez les boutons de zoom. Les illustrations 3D varient par famille et numéro de série. Un aperçu fixe s’affiche sans WebGL 2.
- **Relire** parcourt les relevés déjà acquis. Le curseur et la courbe sélectionnent un vol précis. Le temps passe depuis la barre de **Vue d’ensemble** : **Jour précédent**, **Jour suivant**, **Aller à** (31 jours au plus), **Lecture** et **Revenir au** premier jour. Un jour est un aller-retour, soit deux vols ; les deux moteurs d’un avion avancent ensemble et un moteur seul n’avance pas. Le retour en arrière retire les vols reçus après la date choisie (et annule les révisions postérieures, après confirmation). **Réinitialiser** retire les vols reçus depuis l’ajout du moteur.
- Le diagnostic SHAP explique la sortie de XGBoost. L’estimation de suivi est celle des cinq réseaux LSTM. Les indications et les interventions restent fictives.

## Reconstruction

Depuis ce dossier, avec Node.js et npm installés, lancer les commandes suivantes.

```sh
npm ci
npm ci --prefix engine
npm run 3d
npm run build
```

Le serveur lit `index.html` directement. Le modèle Three.js est assemblé à partir de `engine/main.js`, `engine/model.js`, `engine/metal.js` et `engine/globe.js`. Les scripts de prévisualisation et de précalcul de l’éclairage ne sont utiles que pour retravailler cette géométrie.

## Vérification dans Chrome

Sur une base temporaire dédiée à la recette, lancer le serveur du projet au port 8766. Les tests modifient et restaurent les comptes de démonstration de cette base. Installer Playwright pour Python et Google Chrome, puis exécuter depuis ce dossier les deux commandes suivantes.

```sh
npm test
python3 ../tests/qa-ui-mobile.py
```

Les captures de vérification sont produites dans `.qa/`.
