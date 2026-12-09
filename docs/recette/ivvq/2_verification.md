# V : Vérification

**Question : a-t-on construit le produit conformément aux exigences écrites (document 204) ?**

Les 515 tests de `tests/` vérifient déjà le code fonction par fonction. Les tests automatiques de cette lettre ajoutent la **vérification indépendante** (leçon du 737 MAX, où la certification avait été en partie déléguée au constructeur lui-même) : chaque chiffre est recalculé autrement, à partir des fichiers bruts, avec une formule écrite dans le test, sans réutiliser le code qui l'a produit.

[← Retour à l'index IVVQ](README.md)

## Bilan

| | Total | OK | Partiel | KO | Non fait |
|---|---|---|---|---|---|
| Tests automatiques | 8 (17 cas) | 8 | 0 | 0 | 0 |
| Fiches de test | 12 | 8 | 2 | 1 | 1 |

## Tests automatiques

Fichier : [`tests/ivvq/test_2_verification.py`](../../../tests/ivvq/test_2_verification.py). Lancement : `python -m pytest tests/ivvq/test_2_verification.py -v`.

| Test | Ce qu'il prouve | Exigences | Résultat (2026-12-09, Windows) |
|---|---|---|---|
| VER-A01 | RMSE (11,16) et score NASA (227,2) du modèle retenu sur FD001, recalculés à la main depuis les prédictions versionnées, battent les seuils (18,91 ; 18,97 ; 1 082,6), et la vraie RUL est bien celle du fichier NASA. | SC-01, SC-02, EX-06 | Réussi |
| VER-A02 | Pour les 4 sous-jeux, le RMSE, le score NASA et les surestimations recalculés sont égaux aux chiffres publiés. | EX-11, EX-12 | Réussi (4 cas) |
| VER-A03 | La cible d'entraînement (RUL plafonnée à 125), recalculée depuis le fichier brut, est exactement celle donnée aux modèles, ligne à ligne. | EX-05, CO-08, CO-09 | Réussi |
| VER-A04 | Les 6 capteurs constants, retrouvés sur le brut, sont ceux que le projet retire, et aucun modèle ne les lit. | EX-02, CO-03, CO-04 | Réussi |
| VER-A05 | Supprimer le futur ne change aucune prédiction : le modèle ne lit jamais les vols suivants. | EX-14 | Réussi |
| VER-A06 | La règle d'alerte du produit est identique à la règle recodée dans le test, sur une grille exhaustive de valeurs. | CO-29, IH-07 | Réussi |
| VER-A07 | Domaine de validité des entrées (leçon d'Ariane 5) : une valeur pile à la borne admise est acceptée, une valeur juste au-delà est refusée avec la colonne et la plage. | SE-03 | Réussi (4 cas) |
| VER-A08 | Les fichiers NASA ont le nombre de moteurs annoncé, 26 colonnes et aucune valeur manquante. | EX-01, PA-01 | Réussi (4 cas) |

## Fiches de test

État à jour du 2026-12-09 ; les verdicts de la première campagne sont dans l'[historique](campagnes.md).

| Fiche | Objectif (exigences) | Méthode | Étapes ou preuve | Attendu | Obtenu | Verdict | Testeur, date |
|---|---|---|---|---|---|---|---|
| VER-01 | Scénario nominal dans un vrai navigateur (IH-01, IH-03, IH-04, IH-05) | Démonstration | FD001, moteur 1, « Lecture », attendre la fin, « Révéler la vraie RUL » | Lecture jusqu'au dernier vol puis arrêt ; vraie RUL = `data/RUL_FD001.txt` | Lecture du vol 0 au vol 31, arrêt seul ; vraie RUL affichée 112 = ligne 1 du fichier ; XGBoost 119,6 [104 ; 136], LSTM 122,4, CNN 1D 116,7 ; courbe et intervalle affichés | **OK** | Agent, 2026-12-09 |
| VER-02 | Preuve anti-triche dans le navigateur (EX-14, EX-15) | Démonstration | Moteur 34, pause au vol 41, « Saboter les vols futurs » | Tableau des prédictions identiques | Exception à l'écran (`plotly_chart() got an unexpected keyword argument 'alt'`), due à Streamlit 1.64.0 au lieu de 1.66.1 ([ANO-06](anomalies.md)). L'environnement est réinstallé depuis, mais le bouton n'a **pas** été rejoué dans le navigateur | **KO**, à rejouer | Agent, 2026-12-09 |
| VER-03 | Les quatre autres pages s'ouvrent (IH-02, IH-08, IH-09) | Démonstration | Ouvrir « Comparer », « Explorer », « Expliquer », « Estimer » | Aucune exception, chiffres affichés | Les quatre s'ouvrent ; Comparer : LSTM 11,16, XGBoost 12,73 ; Explorer : 6 capteurs retirés, RUL plafonnée à 125 ; Expliquer : 16 capteurs classés | **OK** | Agent, 2026-12-09 |
| VER-04 | Le modèle bat la référence (SC-01, SC-02, EX-06, EX-07) | Test | `tests/test_exigences.py::test_chiffres_de_test_versionnes_tiennent_les_seuils` ; page « Comparer » ; VER-A01 | RMSE < 18,91, score NASA < 1 082,6 | LSTM 11,16 < 18,91, score NASA 227 < 1 082,6 | **OK** | Agent, 2026-12-09 |
| VER-05 | Le système ne voit ni le futur ni le test (EX-10, EX-14, EX-15) | Test | `tests/test_anti_triche.py`, tests EX-10 de `tests/test_exigences.py`, VER-A05 | Réussis | Réussis, sans saut depuis la régénération des prédictions ; la preuve dans le navigateur reste à rejouer (VER-02) | **PARTIEL** | Agent, 2026-12-09 |
| VER-06 | Alerte au bon moment (CO-29, IH-07) | Test + démonstration | `tests/test_alertes.py` ; INT-01 ; VER-A06 | Les quatre cas autour du seuil sont justes | Réussis ; alerte observée dans le navigateur | **OK** | Agent, 2026-12-09 |
| VER-07 | Entrée invalide refusée avec un message (SE-03) | Test | `tests/test_entrees_invalides.py` (30 tests, dont les 707 moteurs de test) ; VER-A07 | Réussis | Réussis | **OK** | Agent, 2026-12-09 |
| VER-08 | Une panne de modèle ne fait pas planter (robustesse) | Test | `tests/test_pannes.py` | Réussis | Réussis | **OK** | Agent, 2026-12-09 |
| VER-09 | Réponse en moins de 200 ms (EX-23) | Mesure | QUA-A04 (40 appels, machine au repos) ; `scripts/rejouer_pour_le_jury.py` | 95e centile ≤ 200 ms | QUA-A04 : 107 à 193 ms selon le modèle, LSTM retenu 169 ms ; rejeu pour le jury : LSTM 112 ms, XGBoost 73 ms | **OK** | Agent, 2026-12-09 |
| VER-10 | Chaque prédiction et alerte est tracée (SE-04, DO-05) | Test + démonstration | `tests/test_journal.py` ; INT-01 ; INT-A01 | Réussis ; alerte retrouvée dans le journal | Réussis depuis la réinstallation (les 2 échecs venaient d'ANO-06) ; alerte du moteur 34 trouvée dans `alertes_gmao.jsonl` | **OK** | Agent, 2026-12-09 |
| VER-11 | Non-régression (EX-17) | Test | Intégration continue (Linux) ; suite complète sous Windows | Suite verte sur chaque plateforme | Linux vert (document 205). Windows : 507 réussis, 19 échoués, tous expliqués par des [anomalies](anomalies.md) connues (17 encore ouvertes, 2 corrigées depuis : ANO-10) ; Windows absent de l'intégration continue | **PARTIEL** | Agent, 2026-12-09 |
| VER-12 | Revue des 7 exigences vérifiées par relecture (PA-02, DO-04, DO-06, CO-02, CO-30, EX-13, EX-21) | Inspection | Un membre qui n'a pas écrit le code relit avec une liste de points ; CO-02 : relire les figures de distribution de `notebooks/01_donnees.ipynb` | Verdict signé par exigence | Non fait | **NF** | À désigner (membre de l'équipe) |
