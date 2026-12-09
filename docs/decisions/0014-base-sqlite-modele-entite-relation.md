# ADR-0014 : Base SQLite, modèle entité-relation validé avant le schéma SQL

**Statut** : Acceptée par Benjamin le 2026-12-09, à présenter au reste de l'équipe
**Date** : 2026-12-09
**Décideurs** : Benjamin (validation), proposition rédigée avec Claude Code

## Contexte

L'exigence EX-21 demande qu'un schéma entité-relation soit « dessiné et validé avant le schéma SQL » (moteurs, lectures capteurs, prédictions). La règle 7 d'[`AGENTS.md`](../../AGENTS.md) impose d'expliquer et de valider ce modèle avec l'équipe avant de coder. L'exigence EX-22 demande qu'un flux simulé rejoue les cycles du test, appelle l'API et enregistre en base.

Au 2026-12-09, aucune base n'existe. Le flux simulé (`scripts/simuler_flux.py`) écrit un fichier JSON Lines, et l'API écrit son journal et les alertes de la GMAO simulée dans des fichiers (`src/journal.py`). L'API sera hébergée sur Azure Container Apps, en une seule réplique, et l'interface web sur Vercel.

## Décision

**Modèle entité-relation (5 entités).**

- **MOTEUR** : un moteur d'avion suivi (moteur du jeu de test NASA, fichier déposé, ou moteur rejoué par le flux simulé). Attributs : identifiant, sous-jeu, origine, référence (numéro dans le fichier NASA ou empreinte du fichier déposé), premier vol connu (oui ou non), RUL vraie finale (moteur de test NASA seulement), date de création.
- **LECTURE** : les mesures d'un vol d'un moteur (3 réglages de vol, 21 capteurs). Attributs : identifiant, moteur, cycle, réglages, capteurs, date de réception. Un moteur n'a qu'une lecture par cycle : `UNIQUE (id_moteur, cycle)`.
- **MODÈLE** : un modèle entraîné qui prédit la RUL (par exemple l'ensemble de 5 LSTM de FD001). Attributs : identifiant, clé, nom, mode (premier vol connu ou sans origine), sous-jeu, empreinte du fichier de poids, commit.
- **PRÉDICTION** : une RUL estimée par un modèle, pour un moteur, à un cycle. Attributs : identifiant, moteur, modèle, cycle, RUL prédite, bornes de l'intervalle, nature de l'intervalle, fiabilité (mode sans origine), temps de calcul, date. Pas de doublon au recalcul : `UNIQUE (id_moteur, id_modele, cycle)`. Une prédiction au cycle t n'utilise que les lectures de cycle inférieur ou égal à t ; c'est une règle vérifiée par le code et les tests, pas une clé étrangère.
- **ALERTE** : une demande d'intervention envoyée à la GMAO simulée, quand la RUL prédite est inférieure ou égale au seuil. Attributs : identifiant, prédiction, seuil, statut, date de transmission.

**Cardinalités.** Un moteur a zéro, une ou plusieurs lectures. Un moteur reçoit zéro, une ou plusieurs prédictions. Un modèle produit zéro, une ou plusieurs prédictions. Une prédiction déclenche zéro ou une alerte. Les clés étrangères sont vérifiées par SQLite (`PRAGMA foreign_keys = ON`).

**Trois décisions.**

1. **SQLite**, par le module `sqlite3` de la bibliothèque standard de Python (aucune dépendance de plus). En ligne sur Azure, la base vit dans le conteneur : c'est une base de démonstration, vidée au redémarrage, et l'interface le dit.
2. **Les lectures brutes sont gardées**, pas seulement les prédictions, pour pouvoir recalculer une prédiction et vérifier qu'elle n'a utilisé que les cycles reçus jusqu'à t.
3. **Remise à zéro par une commande explicite**, sans purge automatique. La lecture du contenu brut (les lectures) est réservée au rôle supervision (clé d'API) ; les prédictions restent visibles comme aujourd'hui dans les réponses de l'API.

**Validation.** Question posée à Benjamin le 2026-12-09 : « Tu valides ce modèle et les 3 recommandations (SQLite, garder les lectures, remise à zéro à la main) ? ». Réponse : « Je valide ».

La traduction en tables et le code (API, flux simulé, tests) font l'objet d'une PR de code séparée, après cette validation.

## Alternatives envisagées

- **PostgreSQL géré sur Azure** : partagé entre plusieurs copies de l'API et durable, mais avec un coût sur le crédit étudiant, un secret de connexion à gérer et plus de configuration. Écartée : une seule copie de l'API tourne, et la soutenance n'a pas besoin de garder les données plus de quelques jours.
- **SQLite sur un volume Azure Files** (base durable) : écartée, parce que SQLite verrouille mal sur un partage réseau.
- **Garder seulement les prédictions** : plus simple, mais plus aucune vérification ni recalcul possible. Écartée : tout le jeu de test des 4 sous-jeux fait environ 105 000 lectures, quelques mégaoctets.
- **Purge automatique au bout de N jours** : écartée, pour ne pas effacer de données pendant une démonstration et pour écrire moins de code.
- **Une ligne par couple capteur et valeur** (table « longue ») : écartée, parce que le format C-MAPSS est fixe (26 colonnes) et qu'une colonne par capteur est plus simple à lire et à écrire.

## Conséquences

**Positives** :
- EX-21 dispose d'un modèle entité-relation validé avant le schéma SQL, avec cette trace écrite.
- Aucune dépendance de plus, et la démonstration locale reste hors ligne.
- Les lectures gardées permettent de tester qu'aucune prédiction au cycle t n'utilise une lecture postérieure à t.

**Négatives / coûts acceptés** :
- **Base vidée au redémarrage sur Azure** : chaque redémarrage ou nouvelle version du conteneur efface les données ; rien n'est conservé d'une démonstration à l'autre.
- **SQLite inadapté à plusieurs répliques** : chaque copie de l'API aurait sa propre base. L'API doit rester en une seule réplique (déjà imposé par la limitation de débit, gardée en mémoire), ce qui limite la montée en charge.
- La validation vient de Benjamin seul ; le reste de l'équipe ne l'a pas encore vue.
