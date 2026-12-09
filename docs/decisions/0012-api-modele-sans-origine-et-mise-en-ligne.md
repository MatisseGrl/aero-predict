# ADR-0012 : API, modèle « sans origine » pour un moteur suivi en cours de vie, et mise en ligne

**Statut** : Proposée
**Date** : 2026-12-09
**Décideurs** : demandé par Benjamin le 2026-12-09, mis en œuvre avec Claude Code, à valider par l'équipe
**Remplace** : le point 2 de l'[ADR-0010](0010-perimetre-de-la-livraison-finale.md) pour l'API (EX-20), Docker Compose (EX-24) et la mise à disposition (CO-31). Le reste du point 2 (authentification, rôles, base de données, simulateur de flotte, MLflow, Transformer) reste non livré.

## Contexte

Le 2026-12-09, Benjamin a demandé de pouvoir passer par une API en ligne, d'avoir un produit fini, une meilleure présentation, et une estimation de la RUL pour n'importe quelle donnée de moteur, « parce que dans la vraie vie on ne sait sûrement pas quand commence le premier vol ».

Ce dernier point était mesuré et non traité. Les modèles du projet lisent le numéro de cycle (`time_cycles`) et un « écart à l'état initial » calculé sur les premiers cycles observés ([`src/features.py`](../../src/features.py)) : ils supposent d'avoir vu le moteur neuf. Sur le test officiel de FD001, quand le suivi commence 100 cycles après la mise en service, le RMSE de l'ensemble de 5 LSTM passe de 6,09 à 18,04 sur les mêmes 56 moteurs ([`docs/resultats/robustesse/`](../resultats/robustesse/README.md)).

L'ADR-0010 (proposée) déclarait l'API et Docker non livrés, faute de temps.

## Décision

1. **Modèle « sans origine »** ([`src/sans_origine.py`](../../src/sans_origine.py), [`scripts/entrainer_sans_origine.py`](../../scripts/entrainer_sans_origine.py)) : XGBoost et LightGBM, sur les 4 sous-jeux, avec pour seules variables celles des W derniers vols observés après la préparation du projet (dernière valeur lissée et pente de chaque capteur gardé), sans numéro de cycle ni état initial. W = 30 et les familles de variables ont été choisis en validation croisée par moteur, par la règle déjà utilisée dans le projet (baisse du RMSE d'au moins 0,3 et Wilcoxon apparié p < 0,05), sans lire le test. Les 8 modèles (0,17 à 0,22 Mo chacun) sont versionnés dans `models/sans_origine/`.
2. **Propriété prouvée par test** ([`tests/test_sans_origine.py`](../../tests/test_sans_origine.py)) : la prédiction au dernier cycle est identique, à 1e-9 près, si l'on renumérote les cycles ou si l'on retire le début de l'historique, et elle ne dépend pas des cycles postérieurs.
3. **Choix automatique du sous-jeu** pour une donnée quelconque : le nombre de régimes de vol choisit le modèle le plus général compatible, FD003 (un régime, deux modes de panne) ou FD004 (six régimes). Choix vérifié sur les moteurs d'entraînement de FD001 et FD002, jamais vus par ces modèles, sans lire le test.
4. **API FastAPI** ([`api/principal.py`](../../api/principal.py)) : `/sante`, `/modeles`, `/predire` (lignes C-MAPSS ou texte, sous-jeu ou « auto », premier vol connu ou non), `/predire/fichier`, `/moteurs-test/{sous_jeu}/{numero}` ; mêmes refus et mêmes messages que l'application ; chaque appel journalisé ; documentation interactive `/docs`. Le mode « premier vol connu » sert les modèles actuels ; le mode « sans origine » est le mode par défaut pour un fichier inconnu, et son coût est affiché.
5. **Produit** : 5e page « Estimer un nouveau moteur » ; `Dockerfile` et `docker-compose.yml` (API et application) ; job d'intégration continue qui construit l'image et l'interroge ; mise en ligne sur un Space Hugging Face de type Docker (choix de Benjamin, compte `Benassou`), public pour que le jury puisse l'ouvrir. L'image ne contient pas les modèles à arbres « premier vol connu » (231 Mo, non versionnés) : `/sante` le dit.

## Alternatives envisagées

- **Garder les modèles actuels et déclarer la limite** (état au lot 5) : écartée, la limite touche l'usage réel du produit, que la demande de l'équipe vise directement.
- **Entraîner les modèles actuels sur des historiques tronqués au hasard** : non retenue. Le numéro de cycle et l'état initial resteraient faux pour un moteur suivi en cours de vie, et aucune garantie d'invariance ne serait démontrable par test.
- **Réseau de neurones « sans origine »** : non fait, coût d'entraînement de 5 graines sur 4 sous-jeux incompatible avec la date de soutenance. Les arbres s'entraînent en quelques secondes et donnent une propriété prouvable.
- **Héberger sur Render, Vercel ou Streamlit Community Cloud** : écartés pour la mémoire disponible (PyTorch et les modèles demandent environ 2 Go) ou l'absence d'image Docker ; Hugging Face Spaces offre une image Docker gratuite avec assez de mémoire.

## Conséquences

**Positives** :
- Une estimation est possible pour un moteur dont on ne connaît ni l'âge ni le premier vol, avec une invariance démontrée et un écart de RMSE d'au plus 0,12 cycle quand le suivi commence jusqu'à 100 cycles en retard, contre jusqu'à 21,6 cycles pour les modèles actuels ([`docs/resultats/sans_origine/`](../resultats/sans_origine/README.md)).
- Le produit est utilisable par un tiers sans installer Python : par l'API en ligne ou par `docker compose up`.
- EX-20, EX-24 et CO-31 passent de « non livré » à livré ou partiel, selon leurs tests.

**Négatives / coûts acceptés** (obligatoire) :
- Quand le premier vol est connu, le modèle sans origine est moins bon que les modèles actuels sur le test officiel : RMSE de XGBoost sans origine 13,82 contre 12,78 sur FD001, 25,88 contre 23,60 sur FD002, 15,90 contre 11,78 sur FD003, 27,23 contre 24,67 sur FD004. Le choix du mode reste donc une question posée à l'utilisateur.
- W = 30 est le bord de la grille essayée ({10, 20, 30}) : une fenêtre plus longue n'a pas été essayée. Aucune recherche d'hyperparamètres n'a été faite pour ce modèle (réglages finaux du projet repris), ni courbe d'apprentissage.
- La détection automatique ne distingue pas FD001 de FD003, ni FD002 de FD004 : un fichier de FD001 est estimé par le modèle de FD003 (surcoût mesuré sur l'entraînement de 0,1 de RMSE), un cas ambigu par celui de FD004 (surcoût jusqu'à environ 2 de RMSE). Sous 10 cycles, le nombre de régimes n'est pas fiable.
- L'API en ligne est publique, sans authentification ni limitation de débit : un abus est possible. Le format accepté reste celui de C-MAPSS (3 réglages et 21 capteurs) : un vrai moteur avec d'autres capteurs n'est pas couvert.
- L'image Docker n'a jamais été construite sur la machine de l'équipe (moteur Docker arrêté) : sa première construction est celle de l'intégration continue.
- Le code de l'API, du modèle sans origine et de l'image a été écrit avec Claude Code et relu par des agents ; aucun membre de l'équipe ne l'a relu à la date de rédaction.

## Complément du 2026-12-09 (hébergement refusé, protocole complet du modèle sans origine)

Ajouté après la publication de cette ADR, sans modifier ce qui précède.

- **Hébergement** : la création du Space Hugging Face (compte de Benjamin) a été refusée le 2026-12-09 : les Spaces Docker exigent désormais un abonnement PRO, même sur le matériel gratuit. Le point 5 de la décision n'est donc pas réalisé : rien n'est en ligne. Options gratuites étudiées le même jour, à décider par l'équipe : un compte étudiant Azure (crédit sans carte bancaire, l'API complète), Render ou Koyeb (512 Mo de mémoire : une API allégée sans réseaux de neurones), un tunnel Cloudflare depuis la machine de démonstration (sans compte, adresse temporaire).
- **Protocole complet du modèle sans origine** ([résultats](../resultats/sans_origine/README.md)) : la grille de la fenêtre W a été étendue à 50, et les règles écrites avant la mesure retiennent W = 50 (40 pour FD003) et des réglages trouvés par Optuna en validation croisée. Les chiffres du point 1 et des conséquences (W = 30) sont remplacés par ceux-ci : RMSE au test, premier vol connu, de 13,73 (FD001), 24,34 (FD002), 14,82 (FD003), 25,99 (FD004).
- **Conséquence négative nouvelle** : une fenêtre plus longue demande un suivi plus long. L'écart de RMSE à moteurs constants entre un suivi complet et un suivi commencé 100 cycles en retard passe de 0,116 à 1,884 cycle (21,63 pour les modèles actuels). Sous 54 vols observés, l'estimation est marquée « peu fiable » (`NB_VOLS_MIN_FIABLE`, choisi en validation croisée) ; avec 10 vols, le rappel des alertes tombe à 19,8 % en validation croisée sur FD001. La règle de choix de W ne visait que le RMSE. Choisir une fenêtre plus courte pour servir le suivi court serait une nouvelle décision, à prendre par l'équipe en connaissance de ces chiffres, et à écrire comme telle.

## Second complément du 2026-12-09 (corrections du complément précédent et de la décision)

Ajouté après la publication, sans modifier ce qui précède. Relevé par un contrôle croisé des documents (agents).

- **« Protocole complet » était faux** (titre du complément précédent). Le [tableau du protocole](../resultats/sans_origine/README.md) laisse quatre étapes partielles ou non faites : classification (§4, seuil choisi mais non adopté), courbe de validation selon W seulement (§5), importance des variables (§7) et figures (§9). Selon la règle 11 d'`AGENTS.md`, le modèle sans origine n'est donc pas encore « évalué ».
- **Taille des modèles** : après le réentraînement avec les réglages Optuna, les 8 fichiers font de 0,55 Mo (FD004, LightGBM) à 2,97 Mo (FD002, XGBoost), 12,8 Mo au total, et non 0,17 à 0,22 Mo chacun.
- **Conséquence positive « utilisable par l'API en ligne ou par `docker compose up` »** : non réalisée à ce jour. Rien n'est en ligne, et `docker compose up` n'a jamais été lancé ; seule l'image de l'API est construite et interrogée par l'intégration continue.
- **Surcoût du choix automatique du sous-jeu**, remesuré avec W = 50 sur les moteurs d'entraînement (RMSE de XGBoost sans origine, contre le modèle du bon sous-jeu hors pli) : + 0,55 pour un fichier de FD001 estimé par le modèle de FD003, + 0,18 pour FD002 par FD004, + 1,34 pour FD001 par FD004 et + 0,62 pour FD003 par FD004 (cas ambigus). Il remplace « 0,1 » et « environ 2 » des conséquences négatives.
