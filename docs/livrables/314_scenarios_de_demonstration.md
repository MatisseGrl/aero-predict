---
numero: 314
titre: Fiche des scénarios de démonstration
pages_max: 2
date_redaction: 2026-12-09
orientation: paysage
---

Neuf scénarios, **rejoués par un agent (Claude Code), pas par un membre** : `AppTest` pilote l'application sans serveur ; scénarios 8 et 9 : `uvicorn` local, `curl`, client de test, `verifier_api.py`, sans archive. Scénarios 1 à 3 et 6 : 2026-12-08 ; durées des scénarios 4 à 6, plan B, scénarios 7 à 9 : 2026-12-09 (Mac Apple M5 Pro, machine chargée). Scénario 1 aussi rejoué dans un navigateur. Chaque page affiche la ligne « Statut des éléments montrés » : <span class="st-livre">réel</span>, <span class="st-simule">simulé</span>, <span class="st-preenregistre">préenregistré</span> (lu dans un fichier), <span class="st-tiers">fourni par un tiers</span>, <span class="st-non-fonctionnel">non fonctionnel</span>. Scénario 4 : statuts dits à l'oral ; scénario 8 : champ `statuts`.

<table style="table-layout:fixed;width:100%;overflow-wrap:anywhere">
<colgroup></colgroup>
<thead><tr><th style="width:12%">Scénario</th><th style="width:20%">Objectif et gestes</th><th style="width:12%">Statut affiché</th><th style="width:38%">Résultat attendu (observé)</th><th style="width:18%">Plan B</th></tr></thead>
<tbody>
<tr><td><strong>1. Nominal</strong> (5 min)<br>IH-01, IH-03 à IH-05, IH-07, CO-20, CO-27, CO-29, SE-04, DO-05, EX-14, EX-15</td>
<td>Lire un moteur vol par vol, voir l'alerte, le journal. FD001, moteur 34 (203 vols), 3 modèles cochés par défaut : Lecture, Pause, « Révéler la vraie RUL », journal.</td>
<td>prédictions, bornes, alerte, journal : <span class="st-livre">réel</span><br>modèles, demi-largeur et couverture de l'intervalle : <span class="st-preenregistre">préenregistré</span><br>flux de vols, GMAO : <span class="st-simule">simulé</span><br>vraie RUL : <span class="st-preenregistre">préenregistré</span><br>données NASA : <span class="st-tiers">tiers</span></td>
<td>Vol 203, vraie RUL 7 : XGBoost 3,2 (intervalle 0 à 9,1 ; couverture 81 %), LSTM 6,0 (enveloppe 3,2 à 9,6, non calibrée, 48 %), CNN 1D 5,5 (sans intervalle). Première alerte (seuil 30) : vol 181 (XGBoost, LSTM), vol 178 (CNN 1D : fausse alerte, vraie RUL 32). Journal : 609 prédictions, 72 alertes.</td>
<td><code>rejouer_pour_le_jury.py &#45;&#45;moteur 34</code> (LSTM 6,0 ; XGBoost 3,2) ; <code>notebooks/resultats/FD001.ipynb</code>, section 7.</td></tr>
<tr><td><strong>2. Valeur ajoutée</strong> (5 min)<br>IH-06, IH-08, IH-09, CO-21 à CO-26, CO-28, EX-06, EX-07</td>
<td>Pages « Comparer les modèles » (FD001, puis FD003) et « Expliquer une prédiction » (moteur 34).</td>
<td>tableaux et graphiques de « Comparer », couvertures : <span class="st-preenregistre">préenregistré</span><br>contributions des capteurs : <span class="st-livre">réel</span> (calcul natif des arbres)</td>
<td>FD001, RMSE test : référence « moyenne » 43,07, XGBoost 12,78, LSTM 1 réseau 11,46, CNN 1D 11,68, LSTM 5 réseaux 11,16. Écart ensemble contre XGBoost : −1,62 [−3,47 ; +0,15], non concluant (bootstrap sur les moteurs). FD003 : XGBoost 11,78 bat le LSTM 13,30. Moteur 34 : base 86,8 + contributions = 3,2, écart 6,1e-6.</td>
<td><code>pytest tests/test_explicabilite.py tests/test_intervalle.py</code> : 31 réussis, 12,7 s. Chiffres : <a href="../resultats/intervalles/README.md">intervalles</a>, <a href="../resultats/incertitude/README.md">incertitude</a>.</td></tr>
<tr><td><strong>3. Entrées refusées, sabotage, panne</strong> (6 min)<br>SE-03, IH-01, EX-14, EX-15 ; pannes : aucune exigence ne porte encore <code>test_pannes.py</code></td>
<td>Imports refusés (messages sous le tableau), moteur 34 tronqué, « Saboter les vols futurs ». Puis un poids illisible : copie de <code>models/</code> dont un <code>.pt</code> contient du texte, <code>AERO_PREDICT_DOSSIER_MODELES</code> sur cette copie.</td>
<td>refus, sabotage recalculé, avertissement : <span class="st-livre">réel</span><br>colonne « Calculée à l'avance », modèles : <span class="st-preenregistre">préenregistré</span></td>
<td>Moteur 34 tronqué à 1 vol : 125,3 / 125,5 / 122,4 (XGBoost / LSTM / CNN 1D), plafond, pas une estimation. Preuve (AppTest, arrêt au vol 54) : 122,57 / 123,07 / 114,35, identiques avec futur vrai, × 1 000 et effacé, et au fichier précalculé. Dans un navigateur, l'arrêt dépend du moment où l'on appuie sur Pause : les valeurs changent. Poids illisible : page ouverte sans exception, avertissement « CNN 1D indisponible » avec la commande de restauration (<code>git checkout &#45;&#45; models/04h/</code>) ; XGBoost et LSTM prédisent encore. Un <code>.joblib</code> illisible est réentraîné.</td>
<td><code>pytest tests/test_entrees_invalides.py</code> (30 réussis, 4,3 s), <code>tests/test_pannes.py</code> (9, 3,3 s), <code>tests/test_anti_triche.py -k cycles_futurs</code> (2,5 s). Limite : des octets altérés au milieu d'un <code>.pt</code> passent.</td></tr>
<tr><td><strong>4. Mesure en direct</strong> (2 min)<br>CO-20 à CO-22, SC-01, SC-02, EX-15, EX-16, EX-23</td>
<td><code>python scripts/rejouer_pour_le_jury.py</code> : recharge les modèles, prédit les 100 moteurs de test de FD001, recalcule RMSE et score NASA, mesure la latence.</td>
<td>rechargement, prédiction, calcul : <span class="st-livre">réel</span><br>chiffres publiés, latence archivée : <span class="st-preenregistre">préenregistré</span></td>
<td><strong>8,22 à 8,38 s</strong> (3 rejeux de FD001 ; FD002 : 19,39 s ; <a href="../resultats/mesures/README.md">mesures</a>, « Durées de la démonstration »). LSTM 11,16 / 227,2 « identique au rapport » ; XGBoost 12,78 / 232,5 « identique à la référence de cette plateforme » (12,73 : autre machine, ADR-0011 proposée). Latence p95 : LSTM 13,7 à 13,9 ms, XGBoost 6,8 à 6,9 ms (pire archivé 27,2 ms ; objectif 200 ms). Sur FD002 à FD004, « publié » est le fichier de prédictions de la plateforme : « identique » prouve seulement que le calcul retombe sur ce qui a été évalué.</td>
<td><a href="../resultats/mesures/README.md">mesures</a>, <code>docs/resultats/04h/*_test.json</code>.</td></tr>
<tr><td><strong>5. À la demande du jury</strong> (5 min)<br>IH-01, IH-07, CO-01, CO-27, SE-03</td>
<td>Le jury choisit sous-jeu, moteur, seuil ou fichier. Propositions : FD002 moteur 100, FD003 moteur 50.</td>
<td><span class="st-livre">réel</span><br>flux : <span class="st-simule">simulé</span></td>
<td>Dernier vol, vraie RUL contre XGBoost / LSTM / CNN 1D : FD002 moteur 100 (149 vols) 14 contre 16,3 / 13,7 / 13,7 ; FD003 moteur 50 (147 vols) 11 contre 11,3 / 12,8 / 11,8. Sans navigateur : page ouverte en 3,19 s, FD002 en 1,24 s (<a href="../resultats/mesures/README.md">mesures</a>). Moteur 34, seuil 5 : 1 modèle sur 3 alerte ; seuils 30 et 100 : 3 sur 3.</td>
<td>« Début », puis « Tirer un moteur au hasard » ; <code>rejouer_pour_le_jury.py &#45;&#45;sous-jeu FD002 &#45;&#45;moteur N</code>.</td></tr>
<tr><td><strong>6. Cas limite</strong> (4 min)<br>CO-28, SE-03, IH-06</td>
<td>FD004 (six régimes, RMSE d'environ 24), moteur 25 (486 vols). Puis, sur « Tester un moteur », un suivi sans les 100 premiers vols : fichier préparé avant (commande sous le tableau), RUL saisie 39.</td>
<td><span class="st-livre">réel</span> ; vraie RUL : <span class="st-preenregistre">préenregistré</span> (moteur du jeu de test), <span class="st-tiers">tiers</span> (fichier importé, saisie)</td>
<td>Vol 486, vraie RUL 39 : XGBoost 65,1 (+26 ; intervalle 37,1 à 93,1, badge « Rien à signaler »), LSTM 19,7 (enveloppe 15,7 à 23,6, qui exclut 39 ; « Fausse alerte »), CNN 1D 14,8 (« Fausse alerte »). XGBoost surestime de plus de 20 cycles 21 moteurs sur 248, le LSTM 10 (<a href="../resultats/intervalles/README.md">données brutes</a>). Sans les 100 premiers vols : 53,7 / 15,9 / 12,4 (<a href="../resultats/robustesse/README.md">robustesse</a>).</td>
<td><code>rejouer_pour_le_jury.py &#45;&#45;sous-jeu FD004 &#45;&#45;moteur 25</code> (22,98 s). Lancer la lecture tôt.</td></tr>
<tr><td><strong>7. Moteur suivi en cours de vie</strong> (3 min)<br>CO-31 ; ADR-0012 proposée</td>
<td>Page « Estimer un nouveau moteur » : le moteur 34 depuis le cycle 11 (commande sous le tableau), sous-jeu FD001, case « Le premier vol de ce moteur est connu » décochée, « Estimer la RUL ». Puis case cochée : refus.</td>
<td>prédictions et alertes : <span class="st-livre">réel</span><br>mesures du moteur : <span class="st-tiers">tiers</span><br>modèles et calibration des intervalles : <span class="st-preenregistre">préenregistré</span><br>transmission à la GMAO : <span class="st-simule">simulé</span></td>
<td>Mode « sans origine », 193 cycles reçus, cycle final 203 : XGBoost sans origine 2,9 (intervalle 0 à 9,3 ; couverture mesurée 81 %), LightGBM sans origine 2,7 (0 à 9,0 ; 81 %) ; vraie RUL du jeu de test 7 (non affichée par la page) ; 2 modèles sur 2 en alerte ; fiabilité : 193 vols, seuil 54. Mêmes valeurs depuis le cycle 1 ou 101. Sous « auto » : FD003 détecté, 3,9 et 3,4. Case cochée : « Ligne 1 : cycle 11 au lieu de 1 (... à partir de 1 attendus). » Coût si le premier vol est connu : RMSE 13,73 contre 12,78 (FD001, <a href="../resultats/sans_origine/README.md">sans origine</a>).</td>
<td><code>pytest tests/test_page_estimer.py tests/test_sans_origine.py tests/test_api.py</code> (123 réussis, 23,9 s, mesurés le 2026-12-09 sur `ee91f5e`).</td></tr>
<tr><td><strong>8. L'API</strong> (3 min)<br>EX-20, CO-31, SE-03 </td>
<td><code>uvicorn api.principal:app &#45;&#45;port 8000</code>, <code>/docs</code> dans un navigateur, puis le même fichier avec la commande <code>curl</code> sous le tableau.</td>
<td>mêmes 4 statuts, dans le champ <code>statuts</code> de la réponse JSON ; calcul : <span class="st-livre">réel</span> (local, <strong>non en ligne</strong>)</td>
<td>HTTP 200, mode <code>sans_origine</code>, XGBoost 2,92 et LightGBM 2,74 : <strong>les valeurs de la page du scénario 7</strong> ; <code>POST /predire</code> (JSON) et <code>/predict</code> : mêmes valeurs ; <code>/docs</code> : 200. Fichier refusé : HTTP 422 ; sous « auto » : FD003, 3,93 et 3,37.</td>
<td><code>python scripts/verifier_api.py</code> (lance l'API, l'interroge, l'arrête) : « OK » (agent, copie propre de <code>10ea5fc</code> ; durée non archivée), sans arbres ni <code>sorties/</code>.</td></tr>
<tr><td><strong>9. Manipulations imprévues</strong> (3 min)<br>SE-03, CO-31, EX-15</td>
<td>Réglage changé après le calcul, fichier de bruit, moteur en cours de vie sur « Tester un moteur », modèle abîmé.</td>
<td><span class="st-livre">réel</span> (local)</td>
<td><strong>Réponses observées.</strong> (a) Réglage changé après le calcul : le résultat s'efface ; recliquer « Estimer la RUL ». (b) Bruit plausible : <strong>accepté sans avertissement</strong> (seule la plage des capteurs est contrôlée) : moteur 34 bruité de 0,1 à 1 écart-type : accepté, RUL de 3 à 13 selon le tirage, alerte maintenue ; bruit uniforme dans la plage, 200 cycles : RUL de 70 à 85, « fiable ». Refus seulement hors plage d'un capteur (<a href="../resultats/robustesse/README.md">robustesse</a> : 3 moteurs sur 100 à 1 écart-type). (c) « Tester un moteur » refuse un suivi en cours de vie : <strong>utiliser « Estimer »</strong>. (d) Modèle illisible : 200 avec l'autre modèle, avertissement qui le nomme, <code>/sante</code> « degrade », idem sur la page.</td>
<td>(a), (d) : tests du scénario 7. (b), (c) : aucun test ; script jetable, non versionné.</td></tr>
</tbody></table>

**Fichiers.** Scénario 8 : `curl -F fichier=@fd001_34_des_cycle_11.txt -F sous_jeu=FD001 -F origine_connue=false http://localhost:8000/predire/fichier`. Scénario 6 : `awk '$1==25 && ++n>100 {$2=n-100; print}' data/test_FD004.txt > fd004_25_tronque.txt`. Scénarios 7 à 9 : `awk '$1==34 && $2>=11' data/test_FD001.txt > fd001_34_des_cycle_11.txt`. **Refus** : « Ligne 2, colonne op_setting_1 : '0,0009' n'est pas un nombre (…). » ; « Ligne 1, colonne sensor_11 : valeur 47000 hors de la plage admise [46.01 ; 49.37] (…). » ; « Ce fichier ne semble pas venir du sous-jeu FD001 sélectionné. ». **Non refusés** : FD001 sous FD003 ; moins de 10 cycles.

**Check-list, non faite par un membre.** Installer ([kit 313](313_kit_de_transmission.md) §2), `python scripts/preparer_demo.py` (14 min 2 s ; sans lui, seuls les scénarios 7 à 9 marchent). La veille : `rejouer_pour_le_jury.py`, `verifier_api.py`, `tests/test_application.py`, les 9 scénarios. **Mise en ligne : non faite, hébergement à décider**. **Non montré** : authentification, base de données, MLflow, Transformer.
