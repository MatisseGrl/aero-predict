# Essai de remplacement d'un composant

Fichier généré par `scripts/essayer_remplacement.py`. Ne pas modifier à la main : relancer le script.

Question posée (critère C08 de la grille) : que coûte réellement le remplacement du modèle XGBoost de la démonstration par LightGBM, sous la même clé `xgboost_phase3` ? L'essai est mené dans une copie du dépôt. Le dépôt lui-même n'est pas modifié. Ce document donne des mesures, pas une recommandation.

## Conditions de l'essai

- Commit d'origine : `50cece8ca4d6cfb4ec15be8ae1fc73ce370bfb79`, arbre de travail propre au départ : True.
- Date : 2026-12-09T05:28:54.
- Plateforme : macOS-26.6.2-arm64-arm-64bit-Mach-O, Python 3.13.9, 15 cœurs.
- Charge de la machine au départ (moyenne sur 1 minute) : 6.78. Les durées ci-dessous sont celles d'une seule exécution, pas une référence.
- Fichier visé par le remplacement, `models/` et `sorties/` du dépôt inchangés à la fin de l'essai : True. `git status` identique au départ : True (il peut différer si une autre personne modifie d'autres fichiers du dépôt pendant l'essai).

## Modification faite

Modification minimale pour changer le modèle chargé sous la clé. Ce n'est pas le coût pour atteindre un état cohérent du dépôt : voir « Barrières rencontrées ».

1 fichier modifié, 2 lignes ajoutées et 2 supprimées : scripts/generer_predictions_arbres.py.

```diff
--- a/scripts/generer_predictions_arbres.py
+++ b/scripts/generer_predictions_arbres.py
@@ -107,3 +107,3 @@
     "random_forest": CONFIG_RANDOM_FOREST_BASE,
-    "xgboost_phase3": CONFIG_PHASE3,
+    "xgboost_phase3": CONFIG_LIGHTGBM_BASE,
     "lightgbm": CONFIG_LIGHTGBM_BASE,
--- a/scripts/generer_predictions_arbres.py
+++ b/scripts/generer_predictions_arbres.py
@@ -117,3 +117,3 @@
     "random_forest": CONFIG_RANDOM_FOREST_FINAL,
-    "xgboost_phase3": CONFIG_XGBOOST_FINAL,
+    "xgboost_phase3": CONFIG_LIGHTGBM_FINAL,
     "lightgbm": CONFIG_LIGHTGBM_FINAL,
```

## Durée de chaque étape

| Étape | Durée | Code de retour |
|---|---|---|
| Copie du dépôt | 0.7 s |  |
| Suite de tests, copie intacte (référence) | 231.1 s | 0 |
| Remplacement dans la copie (modification minimale) | 0.0 s |  |
| Entraînement des arbres de FD001 | 67.2 s | 1 |
| Inférence en direct (100 moteurs), journal, intervalle, explication, contrat | 3.7 s | 0 |
| Page « Tester un moteur » (AppTest) | 3.6 s | 0 |
| Rejeu pour le jury (FD001) | 7.9 s | 1 |
| Suite de tests, après remplacement | 166.7 s | 1 |

## Résultat de chaque étape

### Entraînement des arbres de FD001

Commande : `python scripts/generer_predictions_arbres.py --sous-jeux FD001`. Code de retour : 1, délai dépassé : False.

Fin de la sortie :

```
Test base (100 moteurs) : RMSE brute 20.45, plafonnee 19.31, NASA 902.7, surestimes > 20 : 11, alertes manquees : 7 | entrainement final 0.5 s
Traceback (most recent call last):
File "<copie temporaire du dépôt>/scripts/generer_predictions_arbres.py", line 1439, in <module>
main()
~~~~^^
File "<copie temporaire du dépôt>/scripts/generer_predictions_arbres.py", line 1424, in main
choix, resume = generer_predictions(arguments.sous_jeux)
~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^
File "<copie temporaire du dépôt>/scripts/generer_predictions_arbres.py", line 1198, in generer_predictions
metriques_test, test_dernier, durees_finales = evaluer_version_finale(
~~~~~~~~~~~~~~~~~~~~~~^
contexte, cle_modele, jeu, config, ecrire_contrat, resultats_cv[jeu], durees_preparation[jeu],
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
durees_cv[jeu],
^^^^^^^^^^^^^^^
)
^
File "<copie temporaire du dépôt>/scripts/generer_predictions_arbres.py", line 886, in evaluer_version_finale
controle_reproduction = controler_reproduction(
cle_modele, jeu, metriques_test, attendus=attendus, references_plateforme=references_plateforme,
)
File "<copie temporaire du dépôt>/scripts/generer_predictions_arbres.py", line 398, in controler_reproduction
assert round(rmse_obtenu, 2) == attendu["rmse"], (
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AssertionError: FD001/xgboost_phase3/base : RMSE test 20.4492 au lieu de 19.7
```

Fichiers réécrits par cette étape (models/ et sorties/predictions/) : sorties/predictions/FD001__random_forest.csv.gz, sorties/predictions/FD001__random_forest.json, sorties/predictions/FD001__reference_naive.csv.gz, sorties/predictions/FD001__reference_naive.json.

Arrêt de l'entraînement : `AssertionError: FD001/xgboost_phase3/base : RMSE test 20.4492 au lieu de 19.7`.
Le chiffre figé est « 19.7 », porté par la constante `ATTENDU_FD001[("xgboost_phase3", "base")]` de `scripts/generer_predictions_arbres.py`, contrôlé par égalité stricte dans `controler_reproduction`.

### Inférence en direct, journal, intervalle, explication, contrat

- Chargement du modèle : fonctionne. duree_s = 0.65 ; messages = ["XGBoost : configuration modifiée depuis l'entraînement, entraîné sur train_FD001 en 0.4 s et sauvegardé (models/FD001__xgboost_phase3.joblib)."] ; indisponibles = {} ; classe_estimateur = lightgbm.sklearn.LGBMRegressor ; nom_affiche_par_le_projet = XGBoost ; en_memoire = False ; description = LightGBM (reglages finaux 04g) (lightgbm, perte native) ; nb_features = 31
- Prédiction en direct (100 moteurs de test) : fonctionne. nb_moteurs = 100 ; duree_s = 1.57 ; rmse = 12.7613 ; score_nasa = 234.63 ; nb_non_finies = 0 ; nb_intervalles = 100 ; natures_intervalle = {'calibre': 100} ; messages_intervalle = []
- Intervalle (demi-largeurs lues par clé de modèle) : present, mais demi-largeurs calibrees pour l'ancien modele de la cle (fichier non recalcule : scripts/calibrer_intervalles.py n'est pas relance par l'essai). fichier_recalcule_par_l_essai = False ; date_calibration = 2026-12-08 ; commit_calibration = ac8a9b2f09fcd6effbbb08982ba932fbefbfe96b ; demi_largeurs_de_la_cle = [5.875144004821777, 10.358196258544922, 21.65131378173828, 15.935722351074219] ; demi_largeurs_lightgbm = [6.167041346483801, 10.7691566834959, 21.188750906036375, 15.689727633252645]
- Journal : fonctionne. nb_evenements_prediction = 100
- Explication d'une prédiction : fonctionne. nb_variables = 31 ; ecart_additivite = 7.105427357601002e-14
- Contrat de prédictions (fichier FD001) : fichier lu sans erreur, mais c'est celui de l'ancien modele (non reecrit par l'essai) : contrat non eprouve sur le remplacant. lecture_et_coherence_sans_erreur = True ; nb_lignes = 13096 ; nom_affiche = XGBoost ; source = scripts/generer_predictions_arbres.py ; rmse_test_du_fichier = 12.779848667747835 ; fichier_reecrit_par_l_essai = False ; date_du_fichier = 2026-12-08T17:36:23

### Page « Tester un moteur » (AppTest, sans serveur)

- Deux tests de la page : 2 tests, 2 réussis, 0 échoués, 0 sautés, 0 échecs attendus (xfail), durée 3.6 s (code de retour 0).

### Rejeu pour le jury (`scripts/rejouer_pour_le_jury.py`)

Code de retour : 1, délai dépassé : False.

Fin de la sortie :

```
==============================================================================
REJEU POUR LE JURY - FD001 - 2026-12-09 05:34
==============================================================================
[1/3] Rechargement des modèles depuis models/ ...
terminé en 0.5 s
[2/3] Prédiction des moteurs de test de FD001 au dernier cycle, puis RMSE et score NASA ...
100 moteurs prédits en 2.3 s
modèle RMSE publié écart score NASA publié écart verdict
LSTM (5 réseaux) 11.16 11.16 -0.00 227.2 227.2 -0.0 identique au rapport
XGBoost 12.76 12.73 +0.03 234.6 223.5 +11.1 ECART
XGBoost : référence de cette plateforme (Darwin/arm64) 12.78 / 232.5, écart -0.0185 / +2.11 (tolérance d'arrondi 0.005 / 0.1).
XGBoost : référence d'origine d'une autre machine (colonne « publié ») 12.73 / 223.5.
[3/3] Latence de 240 prédictions, une série de l'archive (préparation + modèle) ...
modèle médiane p95 max archive médiane / p95 verdict (objectif 200 ms au p95)
LSTM (5 réseaux) 13.1 ms 13.7 ms 14.9 ms 13.4 / 14.2 ms (2026-12-08) objectif tenu
rapport direct / archive : médiane x1.0, p95 x1.0 ; plage du p95 archivé entre 3 séries : 14.0 à 15.4 ms (étendue 1.5 ms)
cohérence (règle : p95 direct <= 1.5 x plus grand p95 des séries archivées, soit 23.1 ms ; ici x0.89) : cohérent
XGBoost 5.9 ms 6.4 ms 7.8 ms 6.4 / 7.1 ms (2026-12-08) objectif tenu
rapport direct / archive : médiane x0.9, p95 x0.9 ; plage du p95 archivé entre 3 séries : 6.9 à 8.0 ms (étendue 1.1 ms)
cohérence (règle : p95 direct <= 1.5 x plus grand p95 des séries archivées, soit 12.0 ms ; ici x0.80) : cohérent
charge de la machine (os.getloadavg, 1 / 5 / 15 min) : 27.97 / 13.49 / 9.41 pour 15 coeurs logiques
COHÉRENCE DIRECT / ARCHIVE : cohérent
==============================================================================
1 ligne(s) en ECART. Durée totale (imports compris) : 7.5 s
==============================================================================
```

## Suite de tests

- Copie intacte (référence) : 495 tests, 494 réussis, 0 échoués, 0 sautés, 1 échecs attendus (xfail), durée 231.1 s (code de retour 0).
- Après remplacement : 495 tests, 480 réussis, 12 échoués, 2 sautés, 1 échecs attendus (xfail), durée 166.7 s (code de retour 1).

Échecs apparus avec le remplacement (absents de la référence) : 12.

Cause : d'après le code du test (lu) croisé avec ce que l'essai a mesuré. Un échec absent de la liste `CAUSES_CONNUES` du script reste « non classé ».

| Test | Ce que le test compare | Cause | Message court |
|---|---|---|---|
| `tests.test_anti_triche::test_cycles_futurs_sans_effet` | la prediction en direct du moteur 1 de FD001 au fichier precalcule (tolerance 1e-4), apres avoir verifie que saboter les vols futurs ne change rien | les fichiers FD001__xgboost_phase3.* n'ont pas été réécrits pendant l'essai (mesuré) : ils restent ceux de l'ancien XGBoost, alors que le modèle chargé est le remplaçant | AssertionError: xgboost_phase3 assert np.float64(1.83859030808145) <= 0.0001 |
| `tests.test_anti_triche::test_direct_egal_precalcule[FD001-xgboost_phase3]` | la prediction en direct d'un moteur au fichier precalcule du sous-jeu (tolerance 1e-4) | les fichiers FD001__xgboost_phase3.* n'ont pas été réécrits pendant l'essai (mesuré) : ils restent ceux de l'ancien XGBoost, alors que le modèle chargé est le remplaçant | AssertionError: FD001/xgboost_phase3, moteur 1 : modele time_cycles rul_directe rul_precalculee ecart_absolu 0 xgboost_phase3 1 125.024358 123.185768 1.838590 1 xgboost_phase3 30 118.843897 117.957077 0.886820 2 xgboost_phase3 31 118.620228 118.303955 0.316272 3 xgboost_phase3 15 125.887042 124.9985... |
| `tests.test_anti_triche::test_direct_egal_precalcule[FD002-xgboost_phase3]` | la prediction en direct d'un moteur au fichier precalcule du sous-jeu (tolerance 1e-4) | les fichiers FD002__xgboost_phase3.* n'ont pas été réécrits pendant l'essai (mesuré) : ils restent ceux de l'ancien XGBoost, alors que le modèle chargé est le remplaçant | AssertionError: FD002/xgboost_phase3, moteur 1 : modele time_cycles rul_directe rul_precalculee ecart_absolu 0 xgboost_phase3 1 123.851766 125.358162 1.506396 1 xgboost_phase3 30 122.341369 124.310524 1.969155 2 xgboost_phase3 31 125.648763 126.872375 1.223612 3 xgboost_phase3 129 115.696143 118.463... |
| `tests.test_anti_triche::test_direct_egal_precalcule[FD003-xgboost_phase3]` | la prediction en direct d'un moteur au fichier precalcule du sous-jeu (tolerance 1e-4) | les fichiers FD003__xgboost_phase3.* n'ont pas été réécrits pendant l'essai (mesuré) : ils restent ceux de l'ancien XGBoost, alors que le modèle chargé est le remplaçant | AssertionError: FD003/xgboost_phase3, moteur 1 : modele time_cycles rul_directe rul_precalculee ecart_absolu 0 xgboost_phase3 1 126.087672 125.295105 0.792567 1 xgboost_phase3 30 125.946944 125.382965 0.563979 2 xgboost_phase3 31 125.567631 124.988708 0.578923 3 xgboost_phase3 116 124.197857 122.456... |
| `tests.test_anti_triche::test_direct_egal_precalcule[FD004-xgboost_phase3]` | la prediction en direct d'un moteur au fichier precalcule du sous-jeu (tolerance 1e-4) | les fichiers FD004__xgboost_phase3.* n'ont pas été réécrits pendant l'essai (mesuré) : ils restent ceux de l'ancien XGBoost, alors que le modèle chargé est le remplaçant | AssertionError: FD004/xgboost_phase3, moteur 1 : modele time_cycles rul_directe rul_precalculee ecart_absolu 0 xgboost_phase3 1 125.192170 125.636009 0.443840 1 xgboost_phase3 30 121.985030 122.769836 0.784806 2 xgboost_phase3 31 124.517136 124.605743 0.088608 3 xgboost_phase3 115 121.248334 119.770... |
| `tests.test_api::test_sante_est_degrade_quand_un_modele_present_est_illisible` | non classé : lire le test | non classée : lire le test | AssertionError: assert 'degrade' == 'ok' - ok + degrade |
| `tests.test_evaluation_sous_jeu::test_verifier_moteur_egal_fichiers_demo[FD001]` | le recalcul depuis les donnees brutes de trois moteurs aux fichiers de la demonstration du sous-jeu | les fichiers FD001__xgboost_phase3.* n'ont pas été réécrits pendant l'essai (mesuré) : ils restent ceux de l'ancien XGBoost, alors que le modèle chargé est le remplaçant | AssertionError: FD001, moteur 1 : cle modele nb_cycles_compares ecart_max identique fichier 0 reference_naive Référence naïve (moyenne) 31 0.000000e+00 True sorties/predictions/FD001__reference_naive.csv.gz 1 random_forest Random Forest 31 2.842171e-14 True sorties/predictions/FD001__random_forest.c... |
| `tests.test_evaluation_sous_jeu::test_verifier_moteur_egal_fichiers_demo[FD002]` | le recalcul depuis les donnees brutes de trois moteurs aux fichiers de la demonstration du sous-jeu | les fichiers FD002__xgboost_phase3.* n'ont pas été réécrits pendant l'essai (mesuré) : ils restent ceux de l'ancien XGBoost, alors que le modèle chargé est le remplaçant | AssertionError: FD002, moteur 1 : cle modele nb_cycles_compares ecart_max identique fichier 0 reference_naive Référence naïve (moyenne) 258 0.000000e+00 True sorties/predictions/FD002__reference_naive.csv.gz 1 random_forest Random Forest 258 2.842171e-14 True sorties/predictions/FD002__random_forest... |
| `tests.test_evaluation_sous_jeu::test_verifier_moteur_egal_fichiers_demo[FD003]` | le recalcul depuis les donnees brutes de trois moteurs aux fichiers de la demonstration du sous-jeu | les fichiers FD003__xgboost_phase3.* n'ont pas été réécrits pendant l'essai (mesuré) : ils restent ceux de l'ancien XGBoost, alors que le modèle chargé est le remplaçant | AssertionError: FD003, moteur 1 : cle modele nb_cycles_compares ecart_max identique fichier 0 reference_naive Référence naïve (moyenne) 233 1.421085e-14 True sorties/predictions/FD003__reference_naive.csv.gz 1 random_forest Random Forest 233 2.842171e-14 True sorties/predictions/FD003__random_forest... |
| `tests.test_evaluation_sous_jeu::test_verifier_moteur_egal_fichiers_demo[FD004]` | le recalcul depuis les donnees brutes de trois moteurs aux fichiers de la demonstration du sous-jeu | les fichiers FD004__xgboost_phase3.* n'ont pas été réécrits pendant l'essai (mesuré) : ils restent ceux de l'ancien XGBoost, alors que le modèle chargé est le remplaçant | AssertionError: FD004, moteur 1 : cle modele nb_cycles_compares ecart_max identique fichier 0 reference_naive Référence naïve (moyenne) 230 0.000000e+00 True sorties/predictions/FD004__reference_naive.csv.gz 1 random_forest Random Forest 230 4.263256e-14 True sorties/predictions/FD004__random_forest... |
| `tests.test_evaluation_sous_jeu::test_modele_sans_reseau_s_execute` | la prediction recalculee par le notebook de resultats FD003 au fichier de la demonstration (assertion du notebook) | les fichiers FD003__xgboost_phase3.* n'ont pas été réécrits pendant l'essai (mesuré) : ils restent ceux de l'ancien XGBoost, alors que le modèle chargé est le remplaçant | AssertionError: La prédiction recalculée diffère du fichier de la démo. |
| `tests.test_mesures::test_rejeu_reel_xgboost_sur_la_plateforme_courante` | le rejeu reel de XGBoost FD001 a la reference figee de la plateforme (REFERENCES_XGBOOST_FINAL_PAR_PLATEFORME, via PUBLIE) | la référence figée est celle de l'ancien XGBoost (REFERENCES_XGBOOST_FINAL_PAR_PLATEFORME) ; le modèle chargé est celui du remplaçant | AssertionError: {'rmse': 12.761303514546174, 'score_nasa': 234.63180514798017, 'ecart_rmse': 0.03130351454617397, 'ecart_nasa': 11.131805147980174, ...} assert 'ECART' == 'identique à ...te plateforme' - identique à la référence de cette plateforme + ECART |

Tests sautés apparus avec le remplacement (couverture perdue, absents des sautés de la référence) : 2.

| Test | Message |
|---|---|
| `tests.test_explicabilite::test_additivite_sur_les_vrais_modeles[xgboost_phase3-FD003]` | modele xgboost_phase3 de FD003 indisponible (lancer python scripts/preparer_demo.py) |
| `tests.test_explicabilite::test_additivite_sur_les_vrais_modeles[xgboost_phase3-FD004]` | modele xgboost_phase3 de FD004 indisponible (lancer python scripts/preparer_demo.py) |

Lecture du code de ces tests : `charger_ou_sauter` charge sans entraîner (`entrainer_si_absent=False`) et saute si le modèle est indisponible. Que l'artefact soit refusé parce que sa configuration a changé est une hypothèse de lecture, non vérifiée par une exécution dédiée. Pourquoi d'autres sous-jeux ne sont pas sautés n'est pas expliqué ici.

## Fichiers de prédictions de la clé

Fichiers `sorties/predictions/FD00X__xgboost_phase3.*` réécrits ou non pendant tout l'essai (entraînement de FD001 seulement, rejeu, suites de tests) :

- FD001 : réécrits [], non réécrits ['FD001__xgboost_phase3.csv.gz', 'FD001__xgboost_phase3.json'].
- FD002 : réécrits [], non réécrits ['FD002__xgboost_phase3.csv.gz', 'FD002__xgboost_phase3.json'].
- FD003 : réécrits [], non réécrits ['FD003__xgboost_phase3.csv.gz', 'FD003__xgboost_phase3.json'].
- FD004 : réécrits [], non réécrits ['FD004__xgboost_phase3.csv.gz', 'FD004__xgboost_phase3.json'].

## Barrières rencontrées

Constantes et fichiers figés sous la clé `xgboost_phase3` (relevés par lecture du code ; le script vérifie que chaque repère existe encore dans la copie). Leur mise à jour n'a pas été faite ni mesurée.

| Fichier | Repère | Rôle | Repère trouvé |
|---|---|---|---|
| `scripts/generer_predictions_arbres.py` | `ATTENDU_FD001` | chiffres de test publies de XGBoost (jeux « base » 19.70 / 852.9 / 9 et « ecart_initial_20 » 13.10 / 237.0 / 2), controles par egalite stricte dans controler_reproduction : c'est ce controle qui arrete l'entrainement | True |
| `scripts/generer_predictions_arbres.py` | `ATTENDU_FD001_FINAL` | chiffres finaux de XGBoost (12.73 / 223.5 / 2), rappeles dans les messages du controle | True |
| `scripts/generer_predictions_arbres.py` | `REFERENCES_XGBOOST_FINAL_PAR_PLATEFORME` | references par plateforme de XGBoost final (Darwin arm64 et Linux x86_64) : le controle de reproduction et le rejeu du jury les lisent | True |
| `scripts/rejouer_pour_le_jury.py` | `PUBLIE` | chiffres publies repris par le rejeu pour le jury et par test_mesures | True |
| `src/contrat_predictions.py` | `MODELES_CONNUS` | nom affiche de la cle xgboost_phase3 (« XGBoost ») : inchange par l'essai, donc affiche pour un modele LightGBM | True |
| `docs/resultats/intervalles/intervalles_FD001.json` | `xgboost_phase3` | demi-largeurs d'intervalle calibrees sur les residus de l'ancien XGBoost, lues par la cle | True |

Coût pour atteindre un état cohérent (entraînement qui va au bout, fichiers de prédictions des quatre sous-jeux réécrits, chiffres figés mis à jour, demi-largeurs d'intervalle recalculées, tests verts) : non mesuré. Les 2 lignes ci-dessus changent le modèle chargé ; elles laissent le dépôt dans un état où le script d'entraînement refuse d'aller au bout.

Nom affiché inchangé : « XGBoost » (`MODELES_CONNUS`) alors que l'estimateur chargé est `lightgbm.sklearn.LGBMRegressor`. La page, le rejeu, le journal et les messages d'erreur affichent donc « XGBoost » pour un modèle LightGBM.

## Ce que ce rapport ne dit pas

- Les causes de la table des échecs viennent de la liste `CAUSES_CONNUES` du script (lecture du code des tests) croisée avec un fait mesuré. Un échec absent de cette liste est « non classé » : le script ne conclut rien pour lui.
- L'intervalle affiché est lu par clé de modèle dans `docs/resultats/intervalles/` : l'essai ne relance pas `scripts/calibrer_intervalles.py`, donc ses demi-largeurs restent calibrées pour l'ancien modèle de la clé.
- Un seul essai, une seule machine : pas de répétition, donc pas d'écart entre exécutions.
- LightGBM est pris avec les réglages déjà présents dans le dépôt (base et finaux 04g), sans nouvelle recherche d'hyperparamètres. Ses chiffres ne disent donc rien sur ce qu'un LightGBM réglé pour ce rôle donnerait.
- Les documents, les figures et les chiffres publiés (rapport, support, matrice de conformité) ne sont pas mis à jour par cet essai : leur coût de mise à jour n'est pas mesuré ici.
- Le script ne décide pas s'il faut faire le remplacement.
