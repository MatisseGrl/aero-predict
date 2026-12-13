# V : Validation

**Question : a-t-on construit le bon produit, celui qui répond au besoin réel de l'utilisateur ?**

Un produit peut respecter toutes ses exigences écrites et ne pas servir à celui qui l'utilise. Le besoin du cahier des charges : un **responsable de maintenance** doit savoir **quand intervenir sur un moteur**, avant la panne. Chaque test de cette lettre est donc un scénario d'usage, jugé sur la vérité du terrain (la vraie durée de vie restante donnée par la NASA), pas sur la seule conformité à une exigence.

[← Retour à l'index IVVQ](README.md)

## Bilan

Les tests automatiques ont changé le 2026-12-09 (agents Claude Code, relus par un agent, **non relus par un membre de l'équipe**). Les deux bilans ci-dessous ne se comparent pas ligne à ligne : ils portent sur deux états différents des tests.

| | Total | OK | Partiel | KO / échec attendu | Non fait |
|---|---|---|---|---|---|
| Tests automatiques, macOS, commit `0d7a008` (17 identifiants, 18 tests, 28 cas) | 28 cas | 24 | 0 | 4 échecs attendus | 0 |
| Tests automatiques, macOS, commit `80cda8d` (mêmes identifiants) | 28 cas | 24 | 0 | 4 échecs attendus | 0 |
| Tests automatiques, macOS, commit `a5b16ef` (après fusion de la branche de la finale `3699aff`) | 28 cas | 26 | 0 | 2 échecs attendus | 0 |
| Tests automatiques, Windows, version antérieure (daté, non relancé depuis) | 9 (13 cas) | 7 | 0 | 2 échecs attendus | 0 |
| Fiches de test (utilisateur réel) | 6 | 0 | 0 | 0 | 6 |

Détail des 28 cas de macOS (`0d7a008`) : VAL-A01 à VAL-A09 font 17 cas (13 réussis, 4 échecs attendus) ; VAL-A10 à VAL-A17 font 11 cas, tous réussis.

Au commit `a5b16ef`, 2 échecs attendus : VAL-A02 sur FD004 et VAL-A04. Aux commits `0d7a008` et `80cda8d`, il y en avait 4 : ces deux-là, plus VAL-A03 du LSTM sur FD003 et sur FD004, disparus avec l'intervalle calibré de la PR 24 (voir la ligne de VAL-A03, cas LSTM). Un « échec attendu » est une vraie limite du produit, mesurée et documentée : le critère n'a pas été assoupli pour faire passer le test. Le test vérifie d'abord que l'état mesuré est **exactement** l'état connu, écrit en dur, avant de se déclarer en échec attendu. Une aggravation comme une amélioration le rend rouge, et un plantage n'est pas pris pour la limite connue.

Les mesures par plateforme et par commit sont dans l'[historique des campagnes](campagnes.md).

### Corrigé le 2026-12-09

Une relecture par un agent a cassé le produit exprès (mutants) pour voir quels tests restaient verts. Elle a trouvé :

- VAL-A02, VAL-A03 et VAL-A05 restaient verts sans aucun modèle : ils lisaient des fichiers archivés (CSV de prédictions), pas le produit ;
- VAL-A01 jugeait la décision d'alerte avec la fonction même du produit ;
- les échecs attendus (`xfail`) avalaient les plantages.

Les tests ont été modifiés en conséquence (détail ligne par ligne dans le tableau ci-dessous). Les résultats de la version précédente venaient de ces fichiers archivés. Recalculés par le produit, ceux de VAL-A02 et VAL-A03 sont identiques (écart maximal de 4,5e-6 cycle sur la RUL du LSTM, de 4,3e-14 sur les bornes des arbres ; mêmes rappels, mêmes moteurs manqués). VAL-A05 ne mesure plus la même chose : il ne regarde plus le jeu de test (« RMSE 11,16 ») mais la validation croisée.

## Tests automatiques

Fichiers : [`tests/ivvq/test_3_validation.py`](../../../tests/ivvq/test_3_validation.py) (VAL-A01 à VAL-A09) et [`tests/ivvq/test_3_validation_scenarios_314.py`](../../../tests/ivvq/test_3_validation_scenarios_314.py) (VAL-A10 à VAL-A17). Lancement : `python -m pytest tests/ivvq/test_3_validation.py tests/ivvq/test_3_validation_scenarios_314.py -v`.

### Décisions du produit jugées sur la vérité du terrain (VAL-A01 à VAL-A09)

Résultats du 2026-12-09, macOS, commits `0d7a008` et `80cda8d` (identiques).

| Test | Question du responsable de maintenance | Exigences | Résultat |
|---|---|---|---|
| VAL-A01 | « Lequel de ces deux moteurs dois-je envoyer en maintenance ? » | IH-05, IH-07, CO-29 | Réussi, 2 cas (LSTM retenu, XGBoost) : le moteur 34 (7 cycles restants) est en alerte, le moteur 1 (112) ne l'est pas. La décision d'alerte est **recalculée dans le test** (RUL prédite <= 30), puis comparée à celle du produit. |
| VAL-A02 | « Sur toute ma flotte, l'outil me prévient-il de chaque moteur proche de la panne ? » (rappel >= 0,95, critère du protocole) | CO-29, EX-11 | La RUL est prédite **par le code d'inférence du produit** (dernier cycle observé de chaque moteur de test), plus aucun CSV archivé. Rappel : FD001 25/25, FD002 61/61, FD003 19/20 : réussis. **FD004 48/53 = 0,906 : échec attendu**, moteurs manqués 15, 42, 73, 77 et 123 (état écrit en dur ; seuil du protocole non tranché par l'équipe, ADR-0012). |
| VAL-A03 | « Si je décide sur la borne basse de la fourchette, est-ce que je laisse passer un moteur dangereux ? » | IH-06, CO-28 | **Trois modèles à fourchette calibrée** (XGBoost, LightGBM, Random Forest), 4 sous-jeux : réussi, aucun moteur à vraie RUL <= 30 n'a une borne basse > 30 (159 moteurs proches de la panne par modèle). Bornes rendues par le produit. |
| VAL-A03, cas LSTM | Même question pour le modèle retenu. | IH-06, CO-28 | **Réussi au commit `a5b16ef` sur les 4 sous-jeux : 0 moteur dangereux laissé passer, sans exception tolérée.** Depuis la PR 24, l'intervalle du LSTM est calibré (90 % visés sur ses prédictions hors pli ; couverture mesurée sur le test : 77 / 68 / 72 / 67 %, [intervalles](../../resultats/intervalles/README.md)). Avant, son enveloppe (min et max des 5 réseaux) n'était pas calibrée, et deux moteurs passaient (échecs attendus aux commits `0d7a008` et `80cda8d`) : FD003 moteur 3 (vraie RUL 27, prédiction 32,34, borne basse 30,91, devenue 23,19) et FD004 moteur 77 (vraie RUL 25, prédiction 38,50, borne basse 33,86, devenue 25,66). Prédictions du LSTM inchangées par la PR 24. Coût : voir « Coût de la borne basse du LSTM » ci-dessous. |
| VAL-A04 | « L'explication du modèle est-elle crédible ? » (les 3 éléments les plus influents sont des capteurs d'usure) | IH-08, CO-25, CO-26 | **Échec attendu** : le 2e élément le plus influent de XGBoost sur FD001 est le numéro de cycle (l'âge du moteur), pas un capteur. Le test exige que le classement soit exactement : sensor_11, time_cycles, puis un capteur. |
| VAL-A09 | Complément de VAL-A04 : « Les capteurs mis en avant suivent-ils vraiment l'usure ? » | IH-08, CO-25, CO-26 | Réussi : les 3 premiers capteurs ont un \|rho\| de Spearman d'au moins 0,5 avec la durée de vie restante (sensor_11 0,718 ; sensor_4 0,702 ; sensor_15 0,666, mesure du 2026-12-09). **Garde-fou de régression, pas une preuve de crédibilité** : le critère a été écrit après la mesure de VAL-A04, et le classement d'influence décrit ce que le modèle utilise, pas que cet usage est juste. |
| VAL-A05 | « Quel modèle dois-je utiliser pour ma flotte ? » | IH-09, CO-24 | Refondé le 2026-12-09 sur la **validation croisée** (le jeu de test n'est plus regardé). Réussi : sur chacun des 3 découpages neufs (graines 1000 à 1002) et pour chaque sous-jeu, le RMSE du meilleur arbre moins celui de l'ensemble de 5 LSTM vaut au moins 0,3 cycle. Moyennes, LSTM contre meilleur arbre : FD001 7,38 contre 8,95 ; FD002 9,50 contre 10,85 ; FD003 7,59 contre 8,55 ; FD004 10,74 contre 11,58. Le test de Wilcoxon de la règle complète n'est pas applicable à 3 valeurs (la plus petite p-valeur possible est 0,25) : c'est un écart à la règle, écrit dans le test. Le critère et la mesure arrivent dans le même commit. Pour FD003 et FD004, la décision reste à l'équipe (docs/04_evaluation.md). |
| VAL-A06 | « On me confie un moteur déjà en service, dont j'ignore les premiers vols : l'outil m'alerte-t-il quand même ? » | CO-29, IH-07 | Réussi : moteur 34 sans ses 100 premiers vols, sous-jeu détecté FD001 ou FD003 (le test le vérifie), estimation « fiable », au moins un modèle en alerte. |
| VAL-A07 | « Mon fichier est refusé : puis-je le corriger seul grâce au message ? » | SE-03 | Réussi : en appliquant littéralement le message (virgule décimale, valeur hors plage), le fichier est accepté. |
| VAL-A08 | « Avec seulement 31 vols, l'outil me dit-il de me méfier ? » | IH-07, SE-03 | Réussi : « peu fiable », avec 31 vols reçus et 54 demandés. Le seuil de 54 est écrit en dur dans le test. |

### Coût de la borne basse du LSTM (mesure du 2026-12-09, pas un critère)

Mesuré sur les mêmes prédictions que VAL-A03 (dernier cycle observé de chaque moteur de test), avant la PR 24 (enveloppe, commit `841dc42`) et après (intervalle calibré, fusion de `3699aff`). Un moteur sain est un moteur à vraie RUL > 30 ; une fausse alerte « sur la borne basse » est un moteur sain dont la borne basse est ≤ 30.

| Décision prise sur | FD001 | FD002 | FD003 | FD004 | Total (548 moteurs sains) |
|---|---|---|---|---|---|
| Borne basse, enveloppe (avant la PR 24) | 1 / 75 | 4 / 198 | 1 / 80 | 8 / 195 | 14 |
| Borne basse, intervalle calibré (après la PR 24) | 1 / 75 | 15 / 198 | 3 / 80 | 19 / 195 | **38** |
| RUL prédite seule | 1 / 75 | 2 / 198 | 1 / 80 | 4 / 195 | 8 |

Sur ces mêmes moteurs, décider sur la RUL prédite seule laisse passer 1 moteur dangereux sur FD003 et 5 sur FD004 (VAL-A02) ; décider sur la borne basse calibrée n'en laisse passer aucun. **Choisir entre la borne basse et la RUL prédite pour déclencher une intervention est une décision d'équipe, non tranchée.** Le produit déclenche aujourd'hui son alerte sur la RUL prédite (seuil de 30 cycles).

### Scénarios de la fiche 314 joués sur l'application et l'API (VAL-A10 à VAL-A17)

Avant le 2026-12-09, aucun test VAL-A ne faisait tourner l'application elle-même. Ces huit tests le font : l'application Streamlit est pilotée par `AppTest` (sans navigateur), l'API par `TestClient`, avec les vraies données C-MAPSS. Ils jouent les scénarios 1, 2, 4, 5, 7, 8 et 9 de [la fiche 314](../../livrables/314_scenarios_de_demonstration.md) (pas le scénario 3, ni le 6). Les six textes de badge que l'utilisateur lit à l'écran sont écrits en dur dans le test : un test qui les relirait dans le produit ne verrait pas un badge « Rien à signaler » collé sur une alerte.

Deux **contrôles négatifs** vérifient que le produit ne se déclenche pas quand il ne faut pas : VAL-A11 (moteur sain) et VAL-A16 (moteur en cours de vie loin de la panne).

| Test | Question du responsable de maintenance | Exigences | Résultat (macOS, `0d7a008` et `80cda8d`) |
|---|---|---|---|
| VAL-A10 | « Le moteur 34 est suivi jusqu'à son dernier vol : l'outil m'alerte-t-il, et l'alerte est-elle juste ? » (scénario 1 ; l'alerte est jugée au dernier vol observé, l'avance de la première alerte n'est pas mesurée) | IH-01, IH-03, IH-05, IH-07, PA-03, SE-04 | Réussi : 203 vols, une RUL finie par vol et par modèle, badge « ALERTE » sur chaque carte avant la révélation, vraie RUL 7 affichée après (celle du fichier officiel), badge « Alerte correcte » ; le journal contient exactement les prédictions attendues et les alertes du journal égalent celles de la boîte de la GMAO simulée. |
| VAL-A11 | « Mon moteur est loin de la panne : l'outil me laisse-t-il tranquille, sans fausse alerte ? » (scénario 1, **contrôle négatif**) | IH-07 | Réussi : moteur 1 de FD001 (vraie RUL 112) : aucun badge rouge, « Rien à signaler » après la révélation, aucune alerte dans le journal ni dans la GMAO, alors que les prédictions sont bien journalisées. |
| VAL-A12 | « L'explication porte-t-elle sur la RUL que je vois à l'écran ? » (scénario 2) | IH-08 | Réussi : valeur de base plus somme des contributions égale la prédiction expliquée, à 1e-3 cycle, et cette prédiction est la RUL XGBoost affichée sur « Tester un moteur » pour le même moteur au même cycle. |
| VAL-A13 | « Sans accéder au code, puis-je retrouver par l'API les critères de succès et les chiffres publiés ? » (scénario 4) | SC-01, SC-02, CO-31, EX-20 | Réussi : les 100 moteurs de test de FD001 interrogés par `GET /moteurs-test` puis `POST /predict` ; RMSE et score NASA du LSTM recalculés dans le test par des boucles explicites ; RMSE < 18,91 et score NASA < 1082,6 ; chiffres identiques, à l'arrondi du rapport près, à ceux que `scripts/rejouer_pour_le_jury.py` tient pour publiés. |
| VAL-A14 | « Le jury me demande un moteur d'un autre sous-jeu : l'application le suit-elle aussi bien ? » (scénario 5) | IH-01, IH-05 | Réussi, 4 cas : FD001 moteur 34, FD002 moteur 100, FD003 moteur 50, FD004 moteur 25. Les trois modèles par défaut répondent, sans avertissement, avec une RUL finie ; la vraie RUL affichée est celle du fichier du sous-jeu ; le badge de chaque carte est celui que le test recalcule. Le test juge la **justesse de l'affichage**, pas l'absence de fausse alerte (FD004 moteur 25 a des fausses alertes connues). |
| VAL-A15 | « Je reprends un moteur en cours de vie : ai-je la même réponse sur la page et par l'API ? » (scénarios 7 et 8) | CO-31 | Réussi : moteur 34 sans ses 10 premiers cycles ; mêmes modèles, mêmes RUL et mêmes alertes sur la page, dans l'API et dans une référence indépendante (appel direct de `so.predire_sans_origine`, à 1e-6), car la page et l'API appellent la même fonction et se comparer l'une à l'autre ne prouverait rien. L'alerte est levée, tracée dans le journal et la GMAO ; avec la case « premier vol connu » cochée, refus identique des deux côtés (écran et HTTP 422). |
| VAL-A16 | « Mon moteur repris en cours de vie est encore loin de la panne : l'outil évite-t-il la fausse alerte ? » (scénarios 7 et 8, **contrôle négatif**) | CO-31 | Réussi : moteur 34 coupé au cycle 100 (vraie RUL 110), 90 vols pour un minimum de 54 : aucune alerte sur la page ni dans l'API, estimation « fiable », prédictions présentes dans le journal avant de constater l'absence d'alerte (sinon « aucune alerte » serait vide de sens). |
| VAL-A17 | « Un modèle du service est abîmé : suis-je quand même servi, et prévenu ? » (scénario 9, cas du modèle abîmé) | CO-31 | Réussi : le XGBoost sans origine de FD001 est remplacé par du texte ; la page et l'API servent la RUL du LightGBM, égale à celle d'un déploiement intact, avec un avertissement qui nomme le modèle illisible ; `GET /sante` dit « degrade ». |

Sans les artefacts (copie du dépôt avec seulement `data/`, `models/04h/*.pt` et `models/sans_origine/*.joblib`), VAL-A13, VAL-A15, VAL-A16 et VAL-A17 tournent ; VAL-A10, VAL-A11, VAL-A12 et VAL-A14 se sautent en indiquant la commande `python scripts/preparer_demo.py`.

Sous Windows, ANO-02 (les modèles XGBoost sans origine ne se relisent pas) laisse seul LightGBM répondre ; VAL-A15 et VAL-A16 exigent alors que la page, l'API et la référence soient identiques sur les modèles réellement servis. VAL-A10 à VAL-A17 n'ont pas été lancés sous Windows : ce comportement est déduit du code et d'une simulation de la panne sur macOS (`installer_un_modele_illisible`).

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
