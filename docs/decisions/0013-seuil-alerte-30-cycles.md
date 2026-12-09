# ADR-0013 : Seuil d'alerte de 30 cycles pour tous les modèles et sous-jeux

**Statut** : Acceptée
**Date** : 2026-12-09
**Décideurs** : l'équipe (décision transmise par Benjamin le 2026-12-09) ; rédaction : Claude Code, à la demande de Benjamin

## Contexte

L'application et l'API déclenchent une alerte quand la RUL prédite est inférieure ou égale au seuil. Ce seuil vaut 30 cycles par défaut (`SEUIL_ALERTE_DEFAUT`, [`src/alertes.py`](../../src/alertes.py)) ; il est réglable de 5 à 100 cycles sur la page « Tester un moteur ». Jusqu'au 2026-12-09, ces 30 cycles étaient une hypothèse de travail : le protocole d'évaluation laissait N, l'horizon de « panne dans les N prochains cycles », à décider avec l'équipe ([`protocole_evaluation.md`](../protocole_evaluation.md), §4).

Le même paragraphe du protocole demande aussi de choisir le seuil de décision en validation : d'abord un rappel minimal (par exemple 0,95), puis la précision maximale sous cette contrainte. Ce choix a été fait le 2026-12-09 pour l'ensemble de 5 LSTM, avec N = 30 ([`resultats/protocole_reseaux/README.md`](../resultats/protocole_reseaux/README.md), commit `22ee9cd`). Les seuils obtenus sont 29,8, 31,0, 30,3 et 33,5 cycles, de FD001 à FD004.

## Décision

N = 30 cycles. L'alerte part si la RUL prédite est inférieure ou égale à 30 cycles, pour tous les modèles et les 4 sous-jeux. Les seuils choisis en validation pour l'ensemble de 5 LSTM ne sont pas adoptés. Aucune raison écrite n'a été transmise avec la décision.

## Alternatives envisagées

- **Seuils choisis en validation pour l'ensemble de 5 LSTM** (29,8 à 33,5 cycles) : écartés par l'équipe.
- **Un seuil choisi en validation pour chaque modèle et chaque sous-jeu** (règle du protocole, §4) : jamais calculé pour les arbres ni pour le CNN 1D ; écarté avec l'option précédente.

## Conséquences

**Positives** :
- Le même seuil vaut dans l'application, dans l'API (qui importe `SEUIL_ALERTE_DEFAUT`) et dans les alertes manquées publiées en Phase 4 ([`04_evaluation.md`](../04_evaluation.md), section 3).
- N est fixé : le point resté ouvert depuis la soutenance 1 est fermé.

**Négatives / coûts acceptés** :
- C'est une exception écrite au protocole d'évaluation ([ADR-0007](0007-protocole-evaluation-obligatoire.md), §4) : le seuil de décision n'est pas choisi en validation.
- Avec 30 cycles, le rappel de validation de l'ensemble de 5 LSTM (prédictions hors pli, découpage de graine 2000) vaut 0,955 sur FD001, 0,932 sur FD002, 0,945 sur FD003 et 0,895 sur FD004. Il est donc sous le minimum de 0,95 sur trois sous-jeux.
- Sur FD004, au test (248 moteurs, dont 53 avec une vraie RUL ≤ 30 cycles), 30 cycles donnent 5 alertes manquées et 4 fausses alertes. Le seuil choisi en validation (33,5 cycles) donne 2 alertes manquées et 7 fausses alertes. Ces chiffres de test sont donnés pour information, après la décision. Sur FD001 à FD003, la précision et le rappel au test sont les mêmes avec les deux seuils.
- Un seuil unique ne tient pas compte de l'erreur propre à chaque modèle : avec le même seuil, un modèle qui surestime la RUL près de la panne manque plus d'alertes.
