---
numero: 314
titre: Fiche des scénarios de démonstration
pages_max: 2
date_redaction: 2026-12-08
orientation: paysage
---

Cinq scénarios pour la démonstration (45 minutes de présentation, dont la démonstration est le cœur). Chaque résultat a été **observé le 2026-12-08, sans serveur** : `streamlit.testing.v1.AppTest` (scénarios 1, 2, 3, 5), lancement du script (scénario 4), sur un Mac arm64 chargé par d'autres tâches. Rien n'a été chronométré dans un navigateur. Statuts de la consigne : <span class="st-livre">réel</span> (exécuté en direct), <span class="st-simule">simulé</span>, <span class="st-preenregistre">préenregistré</span> (lu dans un fichier), <span class="st-tiers">fourni par un tiers</span>, <span class="st-non-fonctionnel">non fonctionnel</span>. Aucun élément montré n'a été observé non fonctionnel.

<table>
<colgroup></colgroup>
<thead><tr><th style="width:8%">Scénario</th><th style="width:16%">Objectif</th><th style="width:11%">Services et exigences</th><th style="width:16%">Statut des éléments</th><th style="width:34%">Résultat attendu (observé)</th><th style="width:15%">Plan B</th></tr></thead>
<tbody>
<tr><td><strong>1. Nominal de bout en bout</strong> (5 min)</td>
<td>Lire un moteur de test vol par vol, voir l'alerte, puis le journal. FD001, moteur 34 (203 vols) : Lecture, pause, « Révéler la vraie RUL », « Journal en direct ».</td>
<td>IH-01, IH-03, IH-04, IH-05, IH-07, CO-20, CO-27, CO-29, SE-04, PA-03, DO-05 ; EX-14, EX-15</td>
<td>prédictions, alerte, journal : <span class="st-livre">réel</span><br>flux de vols, GMAO (<code>alertes_gmao.jsonl</code>) : <span class="st-simule">simulé</span><br>vraie RUL (<code>RUL_FD001.txt</code>) : <span class="st-preenregistre">préenregistré</span><br>données NASA, bibliothèques : <span class="st-tiers">tiers</span></td>
<td>Vol 203, vraie RUL 7 : XGBoost 3,2 (intervalle 0 à 9, couverture mesurée 81 %), LSTM 6,0, CNN 1D 5,5. Premier ALERTE (seuil 30) au vol 181 (XGBoost, LSTM) et 178 (CNN 1D : fausse alerte, vraie RUL 32). Journal : 609 prédictions, 72 alertes, 1 chargement. Calcul des 203 vols : 14,2 s.</td>
<td><code>notebooks/resultats/FD001.ipynb</code>, section 7 : même vérification sur le moteur 42 (156 vols, vraie RUL 10), versionnée avec ses sorties ; ou <code>python scripts/rejouer_pour_le_jury.py &#45;&#45;moteur 34</code>. Aucune capture de l'application n'est versionnée.</td></tr>
<tr><td><strong>2. Valeur ajoutée technique</strong> (5 min)</td>
<td>Comparer, lire un intervalle et sa couverture, expliquer : cocher les 7 modèles ; pages « Comparer les modèles » (FD001, FD003) et « Expliquer une prédiction ».</td>
<td>IH-06, IH-08, IH-09, CO-21, CO-22, CO-24, CO-25, CO-26, CO-28 ; EX-06, EX-07</td>
<td>contributions des capteurs (calcul natif XGBoost), intervalle affiché sur la carte : <span class="st-livre">réel</span><br>tableau et graphique de « Comparer » (métriques lues dans <code>sorties/predictions/*.json</code>), demi-largeurs et couvertures (<code>docs/resultats/intervalles/</code>) : <span class="st-preenregistre">préenregistré</span></td>
<td>FD001, RMSE test : référence « moyenne » 43,07 (score NASA 33 629), XGBoost 12,78, LSTM 5 réseaux 11,16, LSTM 1 réseau 11,46, CNN 1D 11,68. FD003 : XGBoost 11,78 bat le LSTM 13,30, à dire. Couverture sur le test : XGBoost 81 % pour 90 % visés ; enveloppe LSTM 48 %, sans niveau visé (non calibrée). Moteur 34, XGBoost : base 86,8 + contributions = 3,2 cycles, écart 6,1e-6.</td>
<td><code>python -m pytest tests/test_explicabilite.py tests/test_intervalle.py</code> : 29 réussis, 19,5 s. Chiffres : <a href="../resultats/intervalles/README.md">intervalles</a>.</td></tr>
<tr><td><strong>3. Situation dégradée ou limite</strong> (4 min)</td>
<td>Fichier refusé, moteur très court, vols futurs non lus : imports, puis « Saboter les vols futurs » au vol 54 du moteur 34.</td>
<td>SE-03, IH-01 ; EX-14, EX-15</td>
<td>refus, moteur court, sabotage recalculé : <span class="st-livre">réel</span><br>colonne « fichier précalculé » : <span class="st-preenregistre">préenregistré</span></td>
<td>Refus : « Colonnes manquantes dans l'en-tête : sensor_11. » ; « Ligne 1 : 1 valeurs au lieu de 26. » ; « Ligne 1, colonne sensor_11 : valeur 47000 hors de la plage admise [46.01 ; 49.37] ». Moteur 34 tronqué à 1 vol : 125,3 ; 125,5 ; 122,4 (XGBoost, LSTM, CNN 1D). FD004 moteur 141 (19 vols) : 124,1 ; 125,6 ; 130,8 pour 130. Preuve : XGBoost 122,57, LSTM 123,07, CNN 1D 114,35, identiques avec futur vrai, × 1 000, effacé et fichier précalculé (0,3 s).</td>
<td><code>pytest tests/test_entrees_invalides.py</code> (14 réussis, 1,2 s) ; <code>pytest tests/test_anti_triche.py -k cycles_futurs</code> (4,5 s).</td></tr>
<tr><td><strong>4. Mesure devant le jury</strong> (2 min)</td>
<td><code>python scripts/rejouer_pour_le_jury.py</code> : recharge les modèles, prédit les 100 moteurs de test de FD001, recalcule RMSE et score NASA, compare aux chiffres publiés, mesure 100 prédictions.</td>
<td>CO-20, CO-21, CO-22, SC-01, SC-02, EX-15, EX-16, EX-23</td>
<td>rechargement, prédiction, calcul : <span class="st-livre">réel</span><br>chiffres publiés, latence archivée (codés dans le script, <code>docs/resultats/mesures/</code>) : <span class="st-preenregistre">préenregistré</span></td>
<td><strong>Environ 10 s</strong> (9,5 à 12,1 s sur 5 essais ; FD002 : 23,4 s). LSTM 11,16 / 227,2 « identique au rapport » ; XGBoost 12,78 / 232,5 contre 12,73 / 223,5 « dans la tolérance » (ADR-0009, proposée). Latence LSTM : médiane 22 à 25 ms, p95 28 à 36 ms ; XGBoost : 11 à 12 ms et 15 à 19 ms ; objectif de 200 ms tenu. Médianes 1,6 à 1,8 fois l'archive (13,7 et 6,7 ms) : machine chargée, cause non mesurée.</td>
<td><a href="../resultats/mesures/README.md">docs/resultats/mesures/README.md</a> (240 appels par modèle, pire p95 27,7 ms) et <code>docs/resultats/04h/*_test.json</code>.</td></tr>
<tr><td><strong>5. Manipulation à la demande</strong> (5 min)</td>
<td>Le jury choisit sous-jeu, moteur, seuil, modèles, ou importe un fichier. Au moins deux moteurs : proposer FD002 moteur 100, FD003 moteur 50, FD004 moteur 141, ou <code>rejouer_pour_le_jury.py &#45;&#45;moteur N</code>.</td>
<td>IH-01, IH-07, CO-01, CO-27, SE-03</td>
<td><span class="st-livre">réel</span><br>flux de vols : <span class="st-simule">simulé</span></td>
<td>Changer de sous-jeu recharge les modèles en 1,5 à 2,4 s. Au dernier vol, vraie RUL contre XGBoost / LSTM / CNN 1D : FD002 moteur 100 (149 vols) 14 contre 16,3 / 13,7 / 13,7 ; FD003 moteur 50 (147 vols) 11 contre 11,3 / 12,8 / 11,8. Seuil, moteur 34 : à 5, 1 modèle sur 3 alerte ; à 30 et à 100, 3 sur 3 (le seuil ne change que le badge).</td>
<td>« Début », puis « Tirer un moteur au hasard ». Un fichier du jury est accepté si ses valeurs restent dans la plage d'entraînement élargie de 50 % (observé : fichiers tronqués à 1 et 8 vols).</td></tr>
</tbody></table>

Partiels dans la [matrice](../recette/matrice_conformite.md) : IH-03, IH-05, IH-07, DO-05, CO-25 (arbres seulement), CO-28 (couverture sous la cible), EX-16 (XGBoost dépend de la machine) ; IH-04 non testée.

## Check-list de préparation

| Avant | Commande ou geste | Durée |
|---|---|---|
| Cloner le dépôt hors du Bureau synchronisé par iCloud, créer l'environnement ([kit 313](313_kit_de_transmission.md), commande 1), puis lancer `python scripts/preparer_demo.py` | `python scripts/preparer_demo.py` | 22 min, mesurées sur l'état `c77bf83`, non rejouées sur l'état livré |
| Contrôler que tout tient | `python scripts/rejouer_pour_le_jury.py` doit finir par « Aucun écart » ; `python -m pytest tests/test_application.py tests/test_anti_triche.py tests/test_entrees_invalides.py` : 57 réussis, 36,7 s | 1 min |
| Lancer l'application | `streamlit run app/tableau_de_bord.py` ; supprimer `sorties/journal/` avant pour un journal vide ; fermer les autres programmes (latence mesurée sous charge) | 1 min |
| Répéter dans un navigateur réel | les 5 scénarios, et faire les captures de plan B : non fait à ce jour | à prévoir |

## Ce que la démonstration ne montre pas

- **API, base de données, authentification et rôles, Docker Compose, MLflow, Transformer** : non livrés ([ADR-0010](../decisions/0010-perimetre-de-la-livraison-finale.md), proposée). Aucun écran ne les suggère ([matrice](../recette/matrice_conformite.md) : SE-01, SE-02, EX-20, EX-21, EX-24 non satisfaites).
- Un sabotage du passé qui change la prédiction, un historique tronqué (moteur pris en cours de vie), la lecture sur vidéoprojecteur, une prise en main par un tiers depuis un clone neuf, un modèle ou un réglage modifié depuis l'interface, les contributions des capteurs de l'ensemble LSTM (seuls XGBoost et LightGBM).
- Le flux est un rejeu de fichiers de test, pas des vols réels. Le code a été écrit en grande partie avec Claude Code, sous la direction de membres de l'équipe.
