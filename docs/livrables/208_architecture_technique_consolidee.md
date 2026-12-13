---
numero: 208
titre: Architecture technique consolidée (version finale)
pages_max: 2
date_redaction: 2026-12-09
orientation: paysage
---

<style>table{font-size:8pt} p,li{font-size:8.7pt}</style>

## Schéma : chaque composant apparaît une fois, numéroté, avec son statut réel

Légende : <span class="st-integre">implémenté et intégré</span> <span class="st-non-integre">implémenté, non intégré</span> <span class="st-simule">simulé</span> <span class="st-preenregistre">préenregistré</span> <span class="st-tiers">fourni par un tiers</span> <span class="st-non-fonctionnel">non fonctionnel</span>. Flèches : du producteur au consommateur. L'application affiche cette échelle sous chaque titre ([`app/commun.py`](../../app/commun.py)).

<div class="note"><strong>Échelle de maturité de la soutenance 2, état du 2026-12-09</strong> (16, 18, 23 ajoutés ce jour) : intégré 2, 3, 5, 8, 9, 10, 11, 13, 15, 16, 18, 23 ; testé 4 ; prototypé 6, 7, 13b ; spécifié 17, 19, 21, 22 ; 24 refusé ; 18b écrit, jamais lancé ; 20 MLflow, optionnel, sans exigence ; tiers 1, 12, 14.</div>

### A. Frontière « hors ligne » : scripts lancés à la main, ou `preparer_demo.py` (14 min 2 s, essai d'un agent, Mac)

<div class="flux"><div class="boite"><strong>1 Données NASA C-MAPSS</strong>data/*.txt, 26 colonnes<br><span class="st-tiers">fourni par un tiers</span></div><div class="fleche"></div><div class="boite"><strong>2 Préparation</strong>régimes, min-max, lissage<br><span class="st-integre">implémenté et intégré</span></div><div class="fleche"></div><div class="boite"><strong>3 Arbres</strong>entraînement<br><span class="st-integre">implémenté et intégré</span><br><strong>4 Réseaux, arbres sans origine</strong>lancés à la main<br><span class="st-non-integre">implémenté, non intégré</span></div><div class="fleche"></div><div class="boite"><strong>5 Artefacts de modèles</strong>.joblib (arbres), .pt (réseaux)<br><span class="st-integre">implémenté et intégré</span></div><div class="fleche"></div><div class="boite"><strong>6 Prédictions de test</strong>csv.gz + json, contrat v1<br><span class="st-preenregistre">préenregistré</span></div></div>

### B. Frontière « en direct » : deux points d'entrée, `streamlit run` et `uvicorn api.principal:app` ; appels de fonctions entre composants

<div class="flux"><div class="boite"><strong>7 Mesures d'un moteur</strong>moteur de test rejoué, ou fichier importé<br><span class="st-simule">simulé</span></div><div class="fleche"></div><div class="boite"><strong>8 Garde-fous d'entrée</strong>format, plage, taille<br><span class="st-integre">implémenté et intégré</span></div><div class="fleche"></div><div class="boite"><strong>9 Inférence en direct</strong>cycles 1 à t, 7 modèles ; <strong>23 Sans origine</strong>`sans_origine.py`, détection du sous-jeu<br><span class="st-integre">implémenté et intégré</span></div><div class="fleche"></div><div class="boite"><strong>10 Intervalle, alerte, influence</strong>seuil 30<br><span class="st-integre">implémenté et intégré</span></div><div class="fleche"></div><div class="boite"><strong>11 Application</strong>Streamlit, 5 pages dont « Estimer un nouveau moteur », statut affiché<br><span class="st-integre">implémenté et intégré</span></div><div class="fleche"></div><div class="boite"><strong>12 Navigateur du jury</strong>HTTP et WebSocket, localhost<br><span class="st-tiers">fourni par un tiers</span></div></div>

<div class="flux"><div class="boite"><strong>12b Client HTTP</strong>`verifier_api.py` (CI) <span class="st-integre">implémenté et intégré</span><br>curl, autre programme <span class="st-tiers">fourni par un tiers</span></div><div class="fleche"></div><div class="boite"><strong>16 API FastAPI</strong>`api/principal.py`, HTTP, JSON ou fichier, port 8000 en local, 7860 dans l'image<br><span class="st-integre">implémenté et intégré</span> ; <strong>pas en ligne</strong></div><div class="fleche"></div><div class="boite"><strong>8, 23, 9, 10, 13</strong>mêmes fonctions que l'application</div></div>

Flux latéraux : 1, 5 vers 9 ; 9 vers 5 (`.joblib` réécrit) ; 13, 6, 1 vers 11 ; 9, 10, 16 vers 13 ; 10 vers 13b ; 11 vers 16 (direct, ou HTTP si `AERO_PREDICT_API_URL`) ; 8 vers 23.

### C. Autour : journal, preuves, tiers, et ce qui n'est pas construit

<div class="flux"><div class="boite"><strong>13 Journal</strong>evenements.jsonl <span class="st-integre">implémenté et intégré</span><br><strong>13b Boîte GMAO</strong>alertes_gmao.jsonl <span class="st-simule">simulé</span></div><div class="boite"><strong>14 Bibliothèques</strong>pandas, scikit-learn, XGBoost, LightGBM, PyTorch, Optuna, Streamlit, FastAPI<br><span class="st-tiers">fourni par un tiers</span></div><div class="boite"><strong>15 Outils de preuve</strong>rejeu, mesures, matrice, intégration continue (Linux, 3 jobs) <span class="st-integre">implémenté et intégré</span></div><div class="boite"><strong>18 Image Docker</strong>`Dockerfile`, interrogé par le job « image » <span class="st-integre">implémenté et intégré</span><br><strong>18b Compose</strong>`docker-compose.yml` : jamais lancé <span class="st-non-integre">implémenté, non intégré</span></div><div class="boite"><strong>24 Hébergement public</strong>Space refusé le 2026-12-09, rien en ligne, hébergeur à décider<br><strong>17 Base SQL, 19 Simulateur, 20 MLflow, 21 Authentification, 22 Transformer</strong><span class="st-non-fonctionnel">non fonctionnel</span> (non construits)</div></div>

## Composants : interface, preuve, démonstration (numéros repris par le [document 102](102_architecture_technique_etat_de_l_art_composant.md))

| N° | Interface et format | Preuve | Démonstration |
|---|---|---|---|
| 1 à 4 | 26 colonnes ; préparation apprise sur le train ; Optuna des réseaux non rejoué ; protocole des réseaux : `completer_protocole_reseaux.py`, 1 min 39 s à 10 min 30 s sur 10 processus, à la main | [`test_preprocessing.py`](../../tests/test_preprocessing.py), [`04h/README.md`](../resultats/04h/README.md), [`protocole_reseaux`](../resultats/protocole_reseaux/README.md) | « Explorer » |
| 5, 6 | `.joblib` (16 non versionnés ; 8 « sans origine » versionnés) ; `.pt` (40, versionnés) ; 56 prédictions | [`inference.py`](../../src/inference.py), [`contrat_predictions.py`](../../src/contrat_predictions.py) | « Comparer » |
| 7, 8 | Rejeu ou fichier ; 1 Mo, 1 000 cycles ; valeurs non finies ou hors plage refusées | [`test_entrees_invalides.py`](../../tests/test_entrees_invalides.py) | « Tester » |
| 9 | `.pt` illisible : réseau indisponible. `.joblib` illisible : « Tester » réentraîne et réécrit (avertissement) ; API et « Estimer » retirent le modèle, avec avertissement (depuis c20998b) ; `/sante` : `degrade` si un fichier est illisible ou périmé, `ok` avec remarque si un arbre « origine connue » manque. Corruption silencieuse non détectée | [`test_anti_triche.py`](../../tests/test_anti_triche.py), [`test_pannes.py`](../../tests/test_pannes.py), [`test_api.py`](../../tests/test_api.py), [`test_page_estimer.py`](../../tests/test_page_estimer.py), [`test_application.py`](../../tests/test_application.py) | Cartes par modèle |
| 23 | 50 derniers vols (40 pour FD003), sans état initial ; sous-jeu choisi par le nombre de régimes. Suivi en retard de 100 cycles au plus : écart de RMSE 1,884 au plus (modèles actuels : 21,63) ; premier vol connu, FD001 : 13,73 contre 12,78 ; 10 vols : rappel 19,8 % (FD001, validation croisée) ; « peu fiable » sous 54 vols ; arbitrage : à l'équipe ; protocole partiel (détail : 205) | [`sans_origine.py`](../../src/sans_origine.py), [`test_sans_origine.py`](../../tests/test_sans_origine.py) (invariance à 1e-9), [résultats](../resultats/sans_origine/README.md) | « Estimer » |
| 10 | Intervalle (couverture test : arbres 66,5 à 84 % pour 90 % visés, LSTM 19 à 48 %) ; alerte RUL ≤ 30 | [`intervalles/README.md`](../resultats/intervalles/README.md), [`alertes.py`](../../src/alertes.py) | Badge |
| 11, 12, 13, 13b | « Estimer » appelle l'API ; statut par page. Journal : une ligne JSON par événement ; GMAO : fichier | [`test_application.py`](../../tests/test_application.py), [`test_page_estimer.py`](../../tests/test_page_estimer.py), [`journal.py`](../../src/journal.py) | 5 pages |
| 16 | 6 routes dont /predire (alias /predict) et /docs ; 29 tests ; latence HTTP, 240 appels par cas : p95 de 11,3 à 68,4 ms ; ni authentification ni limite de débit | [`principal.py`](../../api/principal.py), [`test_api.py`](../../tests/test_api.py), [mesures](../resultats/mesures/README.md) | `/docs` en local |
| 18, 18b, 24 | Job « image » : trois modes (origine connue : LSTM, CNN 1D). Compose jamais lancé. Non mise en ligne | [`Dockerfile`](../../Dockerfile), [`verifier_api.py`](../../scripts/verifier_api.py) | Non |
| 14, 15 | [`requirements-lock.txt`](../../requirements-lock.txt) ; [`rejouer_pour_le_jury.py`](../../scripts/rejouer_pour_le_jury.py) ; [`tests.yml`](../../.github/workflows/tests.yml) : 3 jobs verts, dernier run terminé 48310617517 (tête cdc2b7f), 443 réussis, 93 sautés ; 536 avec les modèles (22ee9cd)  | [matrice](../recette/matrice_conformite.md), [run](https://github.com/MatisseGrl/aero-predict/actions/runs/48310617517) | Rejeu |

## Services et composants ([matrice](../recette/matrice_conformite.md), `22ee9cd` : 57 satisfaites, 16 partielles, 6 non satisfaites, 1 non testée sur 80 ; 71 % en strict sur le périmètre initial)

| Services : composants qui les réalisent | Statut dans la matrice |
|---|---|
| IH-01, 03, 04, 05, 07 ; CO-27, 29 : 7, 9, 10, 11 ; IH-02 : 1, 11 ; IH-06, CO-28 : 10 ; IH-08, CO-25, 26 : 10, 11 ; IH-09 : 6, 11 ; PA-01 : 1 ; PA-02 : 14 ; PA-03 : 13b ; SE-03 : 8 ; SE-04 : 13 | Satisfaites, sauf CO-25, CO-28, PA-02, SE-03 (partielles) |
| SE-01, 02, 05, DO-03 : aucun ; DO-01 : 1 ; DO-02 : 2 ; DO-04 : 5 ; DO-05 : 6, 13 ; DO-06 : `docs/resultats/` | SE-01, 02, DO-03 non satisfaites ; SE-05, DO-02, 04 à 06 partielles |
| CO-01 à 18, 20 à 22, 24 : 1 à 6 ; CO-19 : 22 ; CO-23 : 3, 4 ; CO-30 : 3 à 6 ; CO-31 : 11, 16 ; EX-01 à 18, 23 ; SC-01, 02 : 2 à 6, 9, 15 | CO-02 non testée ; CO-19 non satisfaite ; CO-23, 30, EX-03, 10, 16 partielles ; EX-13 et CO-31 satisfaites |
| Ajoutés : sans premier vol : 8, 23, 11, 16 ; image : 18, 18b. EX-19 : 22 ; EX-20 : 16 ; EX-21 : 17 ; EX-22 : 7, 11 ; EX-24 : 18, 18b | Hors matrice ; CO-31 satisfaite ; EX-19, 21 non satisfaites ; EX-20 satisfaite ; EX-22, 24 partielles |

## Ce qui a changé depuis septembre et depuis la phase 2, et pourquoi

**Depuis septembre (slide 6).** API (16), image (18) : 2026-12-09 ; 18b jamais lancé ; 24 refusé, rien en ligne. 17, 19 à 22 : aucun code ([ADR-0010](../decisions/0010-perimetre-de-la-livraison-finale.md), [ADR-0012](../decisions/0012-api-modele-sans-origine-et-mise-en-ligne.md), « proposées »).

**Depuis la phase 2.** Démonstration committée le 2026-12-08 ([ADR-0009](../decisions/0009-tolerance-xgboost-et-environnement-fige.md), proposée) ; XGBoost final 12,44 (Linux) à 12,78 (Mac) ([ADR-0011](../decisions/0011-reference-xgboost-par-plateforme.md), proposée). Le 2026-12-09 : 16, 18, 23, page « Estimer » : un suivi commencé 100 cycles en retard fait passer l'ensemble de 5 LSTM de 6,09 à 18,04 de RMSE sur 56 moteurs de FD001 ([robustesse](../resultats/robustesse/README.md)). Depuis c20998b : W de 30 à 50 (40 pour FD003), règle dite écrite avant la mesure (voir 205) ; coût : écart au suivi tardif de 0,116 à 1,884. Même jour : protocole du mode sans origine étendu, partiel ; protocole des 5 LSTM complété pour la courbe d'apprentissage et le seuil choisi en validation (EX-13 satisfaite) ; encore partiel : stabilité du seuil, classifieur dédié, validation croisée imbriquée ; CNN 1D sans courbe ni seuil. Non relu.
