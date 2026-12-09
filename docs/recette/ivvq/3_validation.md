# V : Validation

**Question : a-t-on construit le bon produit, celui qui répond au besoin réel de l'utilisateur ?**

Un produit peut respecter toutes ses exigences écrites et ne pas servir à celui qui l'utilise. Le besoin du cahier des charges : un **responsable de maintenance** doit savoir **quand intervenir sur un moteur**, avant la panne. Chaque test de cette lettre est donc un scénario d'usage, jugé sur la vérité du terrain (la vraie durée de vie restante donnée par la NASA), pas sur la seule conformité à une exigence.

[← Retour à l'index IVVQ](README.md)

## Bilan

| | Total | OK | Partiel | KO / échec attendu | Non fait |
|---|---|---|---|---|---|
| Tests automatiques | 9 (13 cas) | 7 | 0 | 2 échecs attendus | 0 |
| Fiches de test (utilisateur réel) | 6 | 0 | 0 | 0 | 6 |

Un « échec attendu » (`xfail`) est une vraie limite du produit, mesurée et documentée : le critère n'a pas été assoupli pour faire passer le test.

## Tests automatiques

Fichier : [`tests/ivvq/test_3_validation.py`](../../../tests/ivvq/test_3_validation.py). Lancement : `python -m pytest tests/ivvq/test_3_validation.py -v`.

| Test | Question du responsable de maintenance | Exigences | Résultat (2026-12-09) |
|---|---|---|---|
| VAL-A01 | « Lequel de ces deux moteurs dois-je envoyer en maintenance ? » | IH-05, IH-07, CO-29 | Réussi : le moteur 34 (7 cycles restants) est en alerte, le moteur 1 (112) ne l'est pas, pour le LSTM retenu comme pour XGBoost. |
| VAL-A02 | « Sur toute ma flotte, l'outil me prévient-il de chaque moteur proche de la panne ? » (rappel ≥ 0,95, critère du protocole) | CO-29, EX-11 | FD001 25/25, FD002 61/61, FD003 19/20 : réussis. **FD004 48/53 = 0,906 : échec attendu** (seuil du protocole non tranché par l'équipe, ADR-0012). |
| VAL-A03 | « Si je décide sur la borne basse de la fourchette, est-ce que je laisse passer un moteur dangereux ? » | IH-06, CO-28 | Réussi : avec les 3 modèles à fourchette calibrée, **159 moteurs proches de la panne sur 159** sont signalés (4 sous-jeux). |
| VAL-A04 | « L'explication du modèle est-elle crédible ? » (les 3 éléments les plus influents sont des capteurs d'usure) | IH-08, CO-25, CO-26 | **Échec attendu** : le 2e élément le plus influent de XGBoost sur FD001 est le numéro de cycle (l'âge du moteur), pas un capteur. |
| VAL-A09 | Complément de VAL-A04 : « Les capteurs mis en avant suivent-ils vraiment l'usure ? » | IH-08, CO-25, CO-26 | Réussi : les 3 premiers capteurs sont fortement liés à la durée de vie restante (sensor_11 : 0,72 ; sensor_4 : 0,70). Critère écrit après la mesure de VAL-A04, qui reste en échec attendu. |
| VAL-A05 | « Quel modèle dois-je utiliser pour ma flotte ? » | IH-09, CO-24 | Réussi : le modèle retenu (5 LSTM) est à la fois le plus précis (RMSE 11,16) et celui qui manque le moins d'alertes (0) sur FD001. |
| VAL-A06 | « On me confie un moteur déjà en service, dont j'ignore les premiers vols : l'outil m'alerte-t-il quand même ? » | CO-29, IH-07 | Réussi : moteur 34 sans ses 100 premiers vols, estimation « fiable » et en alerte. |
| VAL-A07 | « Mon fichier est refusé : puis-je le corriger seul grâce au message ? » | SE-03 | Réussi : en appliquant littéralement le message (virgule décimale, valeur hors plage), le fichier est accepté. |
| VAL-A08 | « Avec seulement 31 vols, l'outil me dit-il de me méfier ? » | (mode sans origine) | Réussi : « peu fiable », avec 31 vols reçus et 54 demandés. |

## Fiches de test avec un utilisateur réel

Un test automatique ne remplace pas une personne : ces fiches vérifient que le **responsable de maintenance comprend** l'outil et décide seul.

Conditions communes :
- le testeur est un membre de l'équipe **qui n'a pas codé l'application**, dans le rôle d'un responsable de maintenance ;
- il ne reçoit aucune aide pendant le scénario ; un observateur note le temps, les hésitations et les questions posées ;
- l'environnement est conforme au fichier figé (QUA-A03 réussi) ;
- critère commun : le testeur atteint l'objectif seul, et sa réponse est juste.

| Fiche | Besoin utilisateur (exigences) | Scénario donné au testeur | Critère de réussite | Obtenu | Verdict | Testeur, date |
|---|---|---|---|---|---|---|
| VAL-01 | Décider d'une intervention (IH-04 à IH-07, CO-29) | « Voici deux moteurs de FD001 : le 1 et le 34. Lequel envoies-tu en maintenance, et pourquoi ? » | Moteur 34 désigné (vraie RUL 7, alerte), moteur 1 laissé en service (vraie RUL 112), décision justifiée par la RUL ou l'alerte, en moins de 5 minutes | | **NF** | À désigner |
| VAL-02 | Comprendre la fiabilité d'une prédiction (IH-06, CO-28) | « L'écran dit entre X et Y. Qu'est-ce que ça veut dire pour toi ? Peux-tu attendre Y cycles ? » | Le testeur explique que la vraie RUL est probablement dans la fourchette, et qu'il faut se fier à la borne basse pour la sécurité | | **NF** | À désigner |
| VAL-03 | Comprendre pourquoi le modèle prédit cela (IH-08, CO-26) | « Pourquoi le modèle pense-t-il que ce moteur est usé ? » (page « Expliquer une prédiction ») | Le testeur cite les capteurs qui pèsent le plus, lus sur le graphique | | **NF** | À désigner |
| VAL-04 | Choisir le modèle à utiliser (IH-09, CO-24) | « Tu dois choisir un seul modèle pour ta flotte. Lequel, et pourquoi ? » (page « Comparer les modèles ») | Choix justifié par le RMSE, le score NASA ou les alertes manquées affichés | | **NF** | À désigner |
| VAL-05 | Estimer un moteur suivi depuis peu (mode « sans origine ») | « On vient de récupérer 31 vols d'un moteur dont on ignore l'âge. Que peux-tu en dire ? » (page « Estimer un nouveau moteur ») | Le testeur importe le fichier seul et comprend que l'estimation est « peu fiable » (moins de 54 vols) | | **NF** | À désigner |
| VAL-06 | Corriger seul une erreur de fichier (SE-03) | Lui donner un fichier enregistré par Excel en français (virgules décimales), puis un fichier avec une valeur absurde | Le testeur comprend le message et corrige le fichier sans aide | | **NF** | À désigner |
