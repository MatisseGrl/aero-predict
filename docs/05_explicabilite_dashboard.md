# Phase 5 — Explicabilité et tableau de bord

**Statut** : **en cours, non validée.** Ce document est rédigé avant la fin de la phase, à la demande de Matisse (2026-12-09), en exception à la règle 4 d'[`AGENTS.md`](../AGENTS.md) (« ne jamais rédiger `docs/0X_phase.md` sur une phase non terminée »). Il décrit ce qui existe dans le dépôt à cette date et liste, section 4, ce qui manque pour que la phase soit terminée au sens de la Definition of Done ([`cahier_des_charges.md`](cahier_des_charges.md), section 9). Il sera complété par de nouvelles sections datées, sans réécriture de ce qui est écrit ici.

**Rédaction** : assistant IA (Claude Code) avec Matisse, à partir des seules sources versionnées citées. Le code décrit ici a été écrit par Benjamin (avec Claude Code) entre le 2026-11-05 et le 2026-12-09, sur la branche de la PR 15 ; aucun membre de l'équipe ne l'avait relu à la date de rédaction ([`STATUS.md`](STATUS.md), lot 3).

**Termes utilisés** (explication courte) :
- **RUL** (*Remaining Useful Life*) : nombre de vols (cycles) qu'il reste à un moteur avant la panne.
- **Valeur de Shapley** (méthode SHAP) : part d'une prédiction attribuée à chaque variable d'entrée. Une valeur positive allonge la RUL prédite, une valeur négative la raccourcit. Propriété d'additivité : valeur de base + somme des contributions = prédiction.
- **Valeur de base** : la prédiction moyenne du modèle, avant de regarder le moteur (en pratique, proche de la RUL moyenne de l'entraînement).
- **Intervalle** : fourchette autour de la RUL prédite. **Couverture** : part des moteurs dont la vraie RUL tombe dans la fourchette.
- **GMAO** : gestion de maintenance assistée par ordinateur, le logiciel qui recevrait les alertes en exploitation. Ici, elle est simulée par un fichier.

---

## 1. Contexte

Le cahier des charges ([section 5, Phase 5](cahier_des_charges.md)) demande deux choses :
1. **SHAP**, pour identifier les capteurs qui contribuent le plus à une prédiction de panne imminente ;
2. **un tableau de bord** (Streamlit ou Dash) avec la courbe de dégradation en temps réel simulé, un intervalle de confiance de la RUL et des alertes.

En Phase 6 (bonus), ce tableau de bord doit devenir un client de l'API et de la base de données au lieu de tout calculer lui-même.

La Phase 4 a retenu comme modèle principal **l'ensemble de 5 LSTM** (moyenne de 5 réseaux, graines 42 à 46), avec des réserves écrites pour FD003 et FD004 ([`04_evaluation.md`](04_evaluation.md), section 5). Le périmètre livré pour la soutenance finale est fixé par l'[ADR-0010](decisions/0010-perimetre-de-la-livraison-finale.md), statut « Proposée » : explicabilité par les contributions natives des arbres, intervalle, journal, alertes vers une GMAO simulée, page d'exploration des signaux. (voir correction 2)

## 2. Méthode et résultats : explicabilité

### 2.1 Méthode retenue : valeurs de Shapley des arbres, calculées par XGBoost et LightGBM

Code : [`src/explicabilite.py`](../src/explicabilite.py). Le paquet `shap` n'est pas utilisé : XGBoost et LightGBM calculent eux-mêmes les valeurs de Shapley exactes de leurs arbres (`pred_contribs=True` pour XGBoost, `pred_contrib=True` pour LightGBM). Raison écrite dans l'[ADR-0010](decisions/0010-perimetre-de-la-livraison-finale.md) : « sans nouvelle dépendance ».

Exemple chiffré (docstring du module) : valeur de base 100 cycles ; `sensor_11` contribue −30 ; `sensor_4` −12 ; le numéro de cycle +5 ; les autres variables ensemble +2. Total : 100 − 30 − 12 + 5 + 2 = 65 cycles, soit la RUL prédite.

Sur FD001, le modèle à arbres lit 31 variables ([`04_evaluation.md`](04_evaluation.md), section 3.3) : 15 capteurs lissés, leurs 15 écarts à l'état initial (`sensor_XX_ecartinit_20`) et `time_cycles`. Pour parler en capteurs, les contributions des variables issues d'un même capteur sont additionnées (`regrouper_par_capteur`), ce qui conserve l'additivité. Chaque capteur est affiché avec sa grandeur physique (Saxena et al., 2008, tableau 2), par exemple `sensor_11` : pression statique en sortie du compresseur haute pression.

L'importance globale d'un sous-jeu est la moyenne, sur les moteurs de test au dernier cycle observé, de la valeur absolue de la contribution de chaque capteur. Le test sert ici à décrire un modèle déjà entraîné, jamais à le choisir (exigence EX-10).

### 2.2 Vérifications

- **Additivité** (base + somme des contributions = prédiction) : testée à 1e-3 cycle près dans [`tests/test_explicabilite.py`](../tests/test_explicabilite.py), sur un petit modèle entraîné dans le test (`test_additivite_sur_un_petit_modele_entraine_ici`) et sur les vrais modèles, 2 moteurs × 4 cycles par sous-jeu (`test_additivite_sur_les_vrais_modeles`). Écart maximal mesuré : 1,15e-4 cycle sur 288 décompositions ([`STATUS.md`](STATUS.md), lot 3 du 2026-12-08). (voir correction 4)
- **Modèle sans contributions natives** (Random Forest, réseaux) : la fonction renvoie le message « non disponible pour ce modèle », pas une exception (`test_modele_sans_contributions_donne_un_message_et_pas_une_exception`, `test_random_forest_charge_donne_le_message`).
- **Page de l'application** : `test_page_expliquer_une_prediction`.

### 2.3 Résultats

D'après le lot 3 du 2026-12-08 de [`STATUS.md`](STATUS.md) : `sensor_11` est le premier capteur au classement global sur les 4 sous-jeux, et le numéro de cycle (`time_cycles`) est entre le 2e et le 4e rang. Ce classement est recalculé à l'ouverture de la page « Expliquer une prédiction ». Il n'est **archivé dans aucun fichier versionné** (pas de CSV ni de figure dans `docs/resultats/`) : on ne peut pas le relire sans relancer l'application et les modèles.

## 3. Méthode et résultats : tableau de bord

Application Streamlit locale, lancée par `streamlit run app/tableau_de_bord.py` ([`app/tableau_de_bord.py`](../app/tableau_de_bord.py)). Les modèles à arbres (`.joblib`) ne sont pas versionnés : sur un clone propre, `python scripts/preparer_demo.py` les régénère d'abord. (voir correction 3)

| Page | Fichier | Ce qu'elle montre | Exigence du cahier des charges |
|---|---|---|---|
| Tester un moteur (page par défaut) | [`app/vues/prediction_en_direct.py`](../app/vues/prediction_en_direct.py) | Un moteur de test reçoit ses cycles un par un ; à chaque cycle t, chaque modèle coché prédit la RUL à partir des seules mesures 1..t ; la vraie RUL reste cachée jusqu'au bouton « Révéler ». Chaque carte affiche la RUL prédite, son intervalle, sa couverture mesurée et l'alerte. (voir correction 5) Section « Preuve en direct » : saboter les vols futurs ne change pas la prédiction. | Courbe de dégradation en temps réel simulé, intervalle, alertes |
| Comparer les modèles | [`app/vues/comparaison.py`](../app/vues/comparaison.py) | RMSE, score NASA, surestimations et alertes manquées au test pour chaque modèle ; encadré « LSTM : 1 réseau ou 5 ? ». | (Phase 4, présentée au jury) |
| Explorer les signaux | [`app/vues/exploration.py`](../app/vues/exploration.py) | Un capteur d'un moteur d'entraînement avant et après la préparation (normalisation par régime, lissage), sa RUL plafonnée, les capteurs retirés. | (Phase 1, présentée au jury) |
| Expliquer une prédiction | [`app/vues/influence.py`](../app/vues/influence.py) | Classement global des capteurs d'un sous-jeu ; décomposition de la prédiction d'un moteur à un cycle choisi (8 capteurs, les autres regroupés) ; deux phrases de lecture et de limites. XGBoost et LightGBM seulement. | SHAP |
| Estimer un nouveau moteur | [`app/vues/estimer.py`](../app/vues/estimer.py) | RUL d'un moteur inconnu à partir d'un fichier ; modèles « sans origine » si le premier vol n'est pas connu. Même calcul que l'API ; appelle l'API distante si `AERO_PREDICT_API_URL` est définie. | (Phase 6, début de passage en client de l'API) |

### 3.1 Intervalle autour de la RUL

Code : [`src/intervalle.py`](../src/intervalle.py), [`scripts/calibrer_intervalles.py`](../scripts/calibrer_intervalles.py) ; mesures : [`resultats/intervalles/README.md`](resultats/intervalles/README.md).
- **Arbres** : demi-largeur = erreur absolue que 9 prédictions sur 10 ne dépassent pas en validation croisée, par tranche de RUL prédite. Le test ne sert qu'à mesurer la couverture.
- **Ensemble LSTM** : enveloppe (minimum, maximum) des 5 réseaux. Elle ne mesure que l'effet de la graine : ce n'est **pas** un intervalle calibré.

Couverture mesurée sur le test, pour 90 % visés (de FD001 à FD004) : XGBoost 81 / 72 / 84 / 68 % ; enveloppe LSTM 48 / 38 / 19 / 45 %. La méthode n'a pas été retouchée après cette mesure.

### 3.2 Alertes et journal

- **Règle** ([`src/alertes.py`](../src/alertes.py)) : alerte dès que la RUL prédite est inférieure ou égale au seuil. Il y a quatre statuts : alerte correcte, **alerte manquée** (le cas dangereux), fausse alerte, rien à signaler. Seuil par défaut : 30 cycles (`SEUIL_ALERTE_DEFAUT`), une hypothèse de travail que l'équipe n'a pas choisie ([`04_evaluation.md`](04_evaluation.md), section 5).
- **Journal** ([`src/journal.py`](../src/journal.py)) : chaque prédiction, alerte ou entrée refusée est écrite en une ligne JSON dans `sorties/journal/evenements.jsonl`. Les alertes sont aussi ajoutées à `sorties/journal/alertes_gmao.jsonl`, la boîte de réception de la GMAO simulée. Ces dossiers ne sont pas versionnés. Le journal ne fait jamais échouer une prédiction.

## 4. Ce qui manque pour terminer la phase

Relevé le 2026-12-09, contre le cahier des charges et la Definition of Done :

1. **Aucune explicabilité pour le modèle retenu.** Les contributions n'existent que pour XGBoost et LightGBM. L'ensemble de 5 LSTM, modèle principal de la Phase 4, affiche « non disponible pour ce modèle ». Les valeurs de Shapley natives n'existent pas pour un réseau de neurones : il faudrait un estimateur dédié (par exemple `shap.GradientExplainer` ou des gradients intégrés sur PyTorch), qui attribue une contribution à chaque couple (cycle de la fenêtre, capteur), puis les regrouper par capteur. Ce n'est pas commencé. C'est une notion nouvelle au sens de la règle 1 d'`AGENTS.md` : elle doit être expliquée avant d'être codée.
2. **Le paquet `shap` n'est pas utilisé.** Le cahier des charges ([section 7](cahier_des_charges.md)) le liste dans la stack, et l'exigence PA-02 est « partiellement satisfaite » pour cette raison ([`matrice_conformite.md`](recette/matrice_conformite.md)). (voir correction 7) L'ADR-0010 qui justifie ce choix est « Proposée », pas acceptée.
3. **Classement global non archivé** (section 2.3) : il manque un fichier versionné et une figure par sous-jeu, relisibles sans relancer l'application. (voir correction 6)
4. **Intervalle du LSTM non calibré** (section 3.1) : couverture de 19 à 48 % au lieu des 90 % visés pour les arbres. Le cahier demande un « intervalle de confiance de la RUL » ; pour le modèle retenu, ce qui est affiché n'en est pas un.
5. **Seuil d'alerte non choisi** (section 3.2) : 30 cycles est une hypothèse. Benjamin a écrit le 2026-12-09 `scripts/completer_protocole_reseaux.py` (commit `15c7df1`), qui choisit ce seuil en validation pour les 5 LSTM. Les résultats ne sont pas encore committés à la date de rédaction. (voir correction 1)
6. **Tableau de bord encore autonome** : sauf la page « Estimer un nouveau moteur », il calcule tout lui-même dans un seul processus. Le passage en client de l'API et de la base relève de la Phase 6 (bonus), où aucune base n'existe.
7. **Definition of Done** : validation par l'équipe non faite ; résumé vulgarisé pour Notion non rédigé.

## 5. Décisions et compromis

- **Contributions natives des arbres plutôt que le paquet `shap`** ([ADR-0010](decisions/0010-perimetre-de-la-livraison-finale.md), « Proposée ») : aucune dépendance de plus, valeurs exactes pour les arbres, additivité vérifiée par les tests. Coût : rien pour les réseaux, donc rien pour le modèle retenu.
- **Contributions regroupées par capteur** : plus lisibles pour un jury (« sensor_11 » plutôt que « sensor_11 » + « sensor_11_ecartinit_20 »). Coût : on ne voit plus si c'est la valeur lissée ou l'écart à l'état initial qui pèse.
- **Enveloppe des 5 LSTM comme intervalle** : réutilise des réseaux déjà entraînés, sans calcul de plus. Coût : non calibrée, couverture mesurée faible, et publiée telle quelle.
- **Seuil d'alerte unique de 30 cycles** pour tous les modèles et sous-jeux, en attendant un choix en validation. (voir correction 1)

## 6. Limites

- Une contribution dit **ce que le modèle a utilisé, pas ce qui cause la panne**. Deux capteurs qui dérivent ensemble se partagent la contribution ([`src/explicabilite.py`](../src/explicabilite.py), docstring, « Limites »).
- Le numéro de cycle (`time_cycles`) est parmi les premiers contributeurs : une part de la prédiction vient de l'âge du moteur, pas de son état mesuré.
- L'application est une démonstration locale à un seul utilisateur, sans authentification (SE-01 et SE-02 non satisfaites, [`matrice_conformite.md`](recette/matrice_conformite.md)). (voir correction 7)
- Les données sont simulées (C-MAPSS) : les capteurs les plus influents valent pour ce simulateur, pas pour un moteur réel.

---

## Corrections du 2026-12-09

Section ajoutée le 2026-12-09 par Claude Code, à la demande de Benjamin. Un contrôle croisé du document, fait par un agent IA, a relevé 7 défauts. Chacun a été vérifié contre les sources versionnées avant d'être écrit ici. Le texte des sections 1 à 6 n'est pas modifié : seul un renvoi « (voir correction N) » est ajouté à côté de chaque phrase concernée. Ces corrections ne sont pas validées par l'équipe ; la phase reste en cours.

### Correction 1. Résultats du protocole du LSTM : committés depuis `22ee9cd` (section 4, point 5 ; section 5)

La phrase « Les résultats ne sont pas encore committés à la date de rédaction » était exacte quand elle a été écrite : ce document date du commit `93dccd6` (2026-12-09, 11 h 59), les résultats du commit `22ee9cd` (2026-12-09, 14 h 12). Elle est dépassée depuis.

Les résultats sont dans [`resultats/protocole_reseaux/README.md`](resultats/protocole_reseaux/README.md), pour l'ensemble de 5 LSTM, avec un découpage en plis qui n'a servi à aucun choix (graine 2000). Pour N = 30, la classe positive est « RUL vraie ≤ 30 cycles » ; l'alerte part si la RUL prédite est inférieure ou égale au seuil. Le seuil est choisi sur les prédictions hors pli : parmi les seuils de rappel ≥ 0,95, celui de précision maximale. Le test ne sert qu'à rapporter.

| Sous-jeu | Seuil choisi en validation (cycles) | Test : précision / rappel |
|---|---|---|
| FD001 | 29,8 | 0,962 / 1,000 |
| FD002 | 31,0 | 0,968 / 1,000 |
| FD003 | 30,3 | 0,950 / 0,950 |
| FD004 | 33,5 | 0,879 / 0,962 |

Ce qui ne change pas (section 5, dernier point) : ces seuils valent pour l'ensemble de 5 LSTM seulement. L'application et [`src/alertes.py`](../src/alertes.py) gardent 30 cycles par défaut (`SEUIL_ALERTE_DEFAUT`), réglables de 5 à 100 cycles sur la page « Tester un moteur ». Aucune décision de l'équipe n'adopte les seuils choisis en validation.

### Correction 2. Le périmètre n'est pas « fixé » par l'ADR-0010 (section 1)

L'[ADR-0010](decisions/0010-perimetre-de-la-livraison-finale.md) a le statut « Proposée », et ses décideurs sont « à valider par l'équipe ». Elle propose ce périmètre ; elle ne le fixe pas. Les documents à déposer le disent : « Aucun périmètre modifié n'est décidé » ([204](livrables/204_specifications_exigences_testables.md)) ; le calcul « hors bonus » n'est « pas un périmètre décidé par l'équipe » ([310](livrables/310_cahier_de_recette_matrice_de_conformite.md)).

### Correction 3. Une partie des modèles est versionnée (section 3)

« Les modèles à arbres (`.joblib`) ne sont pas versionnés » est vrai pour les 16 fichiers `models/FD00X__<modèle>.joblib` (référence naïve, Random Forest, XGBoost, LightGBM, 4 sous-jeux). La ligne `*.joblib` du [`.gitignore`](../.gitignore) les exclut, et `python scripts/preparer_demo.py` les régénère.

C'est faux pour les 8 modèles « sans origine » (XGBoost et LightGBM, 4 sous-jeux) de [`models/sans_origine/`](../models/sans_origine/). Une exception du même fichier les versionne (`!models/sans_origine/*.joblib`) ; ils servent à la page « Estimer un nouveau moteur » et à l'API. Les poids des réseaux, dans [`models/04h/`](../models/04h/) (40 fichiers), sont versionnés aussi. Vérification : `git ls-files models/`.

### Correction 4. « 288 décompositions » : aucun calcul versionné ne produit ce nombre (section 2.2)

Le seul test qui mesure l'additivité sur les vrais modèles, `test_additivite_sur_les_vrais_modeles` ([`tests/test_explicabilite.py`](../tests/test_explicabilite.py)), produit 64 décompositions : 4 sous-jeux × 2 modèles (XGBoost, LightGBM) × 2 moteurs (1 et 20) × 4 cycles (le 1er, le 5e, le milieu, le dernier). Il vérifie que chaque écart est inférieur à 1e-3 cycle ; il n'enregistre pas l'écart maximal.

Le nombre 288 et l'écart de 1,15e-4 cycle apparaissent pour la première fois dans [`STATUS.md`](STATUS.md) (commit `a3bb43b`, 2026-12-08). Aucun script, test ou fichier de résultats versionné ne les produit (recherche `git log -S` sur tout le dépôt) : ils ne sont pas relisibles. Ce qui l'est : la borne de 1e-3 cycle sur 64 décompositions (test ci-dessus), et un écart de 6,1e-6 cycle sur la décomposition de la figure 2 (correction 6). La même valeur de 1,15e-4 est reprise pour CO-25 dans [`exigences.csv`](exigences/exigences.csv), donc dans la matrice.

### Correction 5. Toutes les cartes n'ont pas d'intervalle (section 3, page « Tester un moteur »)

Une carte n'affiche un intervalle, et sa couverture mesurée, que si le modèle en a un (fonction `afficher_carte` de [`app/vues/prediction_en_direct.py`](../app/vues/prediction_en_direct.py) ; fonction `intervalle_modele` de [`src/inference.py`](../src/inference.py)) :

| Modèle | Intervalle affiché |
|---|---|
| Random Forest, XGBoost, LightGBM | demi-largeur calibrée en validation croisée (`MODELES_INTERVALLE_ARBRES`) |
| Ensemble de 5 LSTM | enveloppe des 5 réseaux, non calibrée |
| Référence naïve, LSTM (1 réseau), CNN 1D | aucun |

L'alerte est affichée sur toutes les cartes. La sélection par défaut de la page (XGBoost, ensemble de 5 LSTM, CNN 1D : `MODELES_PAR_DEFAUT`) montre donc une carte sans intervalle, celle du CNN 1D (figure 1).

### Correction 6. Figures (règle 6 d'`AGENTS.md`)

Le document n'avait aucune figure. Deux sont ajoutées, sur le même cas : le moteur de test 34 de FD001, au dernier cycle observé (203). C'est le moteur de test de FD001 dont la vraie RUL finale est la plus courte (7 cycles) : le cas de « panne imminente » du cahier des charges. Ce choix sert à illustrer ; il ne règle ni ne choisit rien (EX-10).

**Figure 1. Page « Tester un moteur »**, modèles cochés par défaut, après lecture des 203 cycles. Capture faite le 2026-12-09 sur le commit `08b2251`, application lancée en local (`streamlit run app/tableau_de_bord.py`), avec les modèles à arbres régénérés en local (non versionnés, correction 3).

![Page « Tester un moteur » : cartes XGBoost, LSTM (5 réseaux) et CNN 1D, puis la courbe de la RUL prédite cycle par cycle](figures/05_capture_tester_un_moteur_FD001_moteur34.png)

Lecture : XGBoost prédit 3,2 cycles, entre 0 et 9 (couverture mesurée sur le test : 81 %). L'ensemble de 5 LSTM prédit 6,0 cycles, entre 3 et 10 (enveloppe non calibrée, couverture mesurée : 48 %). Le CNN 1D prédit 5,5 cycles, sans intervalle. Les trois cartes sont en alerte (seuil de 30 cycles). La bande bleue de la courbe est l'intervalle de XGBoost.

**Figure 2. Décomposition de la prédiction de XGBoost**, même moteur, même cycle. Elle est produite par [`scripts/generer_figure_decomposition.py`](../scripts/generer_figure_decomposition.py), qui appelle `decomposer_prediction` de [`src/explicabilite.py`](../src/explicabilite.py) et vérifie l'additivité par une assertion. Pour la refaire (sur un clone propre, après `python scripts/preparer_demo.py`) : `python scripts/generer_figure_decomposition.py`.

![Décomposition de la prédiction de XGBoost, FD001, moteur 34, cycle 203 : valeur de base, 8 capteurs, autres capteurs, prédiction](figures/05_decomposition_FD001_moteur34.png)

Lecture : valeur de base 86,8 cycles ; `sensor_11` −20,7 ; `sensor_4` −12,0 ; `sensor_15` −11,9 ; numéro de cycle +9,1 ; `sensor_20` −7,7 ; `sensor_7` −7,6 ; `sensor_12` −6,7 ; `sensor_21` −6,4 ; les 8 autres capteurs ensemble −19,7. Total : 3,2 cycles, la prédiction de la figure 1 (vraie RUL : 7 cycles). Écart entre ce total et la sortie du modèle : 6,1e-6 cycle. Sur ce moteur, le numéro de cycle allonge la RUL prédite. Les limites de la section 6 s'appliquent : une contribution dit ce que le modèle a utilisé, pas ce qui cause la panne.

**Classement global des capteurs** (section 2.3 ; section 4, point 3) : il n'est pas refait ici. Un autre travail en cours prépare l'explicabilité des arbres et du LSTM, dont un classement global des capteurs (branche `claude/explicabilite`, non poussée au 2026-12-09, PR à venir ; la PR 21, `claude/interface-web`, ne contient que l'interface web). Le fichier versionné et la figure demandés au point 3 de la section 4 doivent venir de ce travail : la branche contient `docs/resultats/explicabilite/`, dont `importance_capteurs.csv` et une figure par sous-jeu.

### Correction 7. Matrice citée sans son commit ; statut des exigences de la phase (sections 4 et 6)

Les liens vers [`matrice_conformite.md`](recette/matrice_conformite.md) ne disent pas quelle version est lue. À la rédaction, la matrice versionnée était celle du commit testé `6f02751` (générée le 2026-12-09 à 8 h 50). La version courante est celle du commit testé `22ee9cd` (générée le 2026-12-09 à 14 h 16, 536 tests réussis). Les statuts ci-dessous sont les mêmes dans les deux versions.

| Exigence | Objet | Statut au commit `22ee9cd` |
|---|---|---|
| IH-06 | afficher l'intervalle de confiance de la RUL | satisfaite |
| IH-07 | afficher les alertes d'intervention | satisfaite |
| IH-08 | afficher l'influence des capteurs | satisfaite |
| CO-26 | identifier les capteurs les plus influents | satisfaite |
| CO-25 | mesurer l'influence des capteurs | partiellement satisfaite : rien pour l'ensemble LSTM ni pour le Random Forest |
| CO-28 | estimer l'intervalle de confiance | partiellement satisfaite : couverture sous les 90 % visés, enveloppe LSTM non calibrée |
| PA-02 | fournir les bibliothèques ML/DL et SHAP | partiellement satisfaite : le paquet `shap` n'est ni listé ni importé |

---

## Décisions du 2026-12-09

Décisions annoncées par Benjamin le 2026-12-09, après les corrections ci-dessus. Elles sont écrites ici sans modifier ce qui précède.

1. **Ce document et ses corrections** : validés par Benjamin. La phase reste en cours.
2. **ADR-0010** : validée par l'équipe ; son statut passe à « Acceptée » ([ADR-0010](decisions/0010-perimetre-de-la-livraison-finale.md)). La correction 2 décrit l'état d'avant cette décision. Le Transformer (CO-19) n'est pas prévu pour le moment.
3. **Seuil d'alerte** : l'équipe garde 30 cycles pour tous les modèles et sous-jeux ([ADR-0013](decisions/0013-seuil-alerte-30-cycles.md)). Les seuils choisis en validation pour l'ensemble de 5 LSTM (correction 1) ne sont pas adoptés. Coût écrit dans l'ADR : avec 30 cycles, le rappel de validation de l'ensemble de LSTM est sous le minimum de 0,95 du protocole sur FD002, FD003 et FD004 (0,895 sur FD004).

État des points de la section 4 après ces décisions :

| Point | Sujet | État au 2026-12-09 |
|---|---|---|
| 1 | Explicabilité du modèle retenu (LSTM) | ouvert ; travail en cours sur la branche `claude/explicabilite` (gradients intégrés du LSTM, PR à venir) |
| 2 | Paquet `shap` non utilisé | choix couvert par l'ADR-0010, acceptée ; le critère de PA-02 (« SHAP listé et importé ») reste non tenu à la lettre |
| 3 | Classement global non archivé | ouvert ; archivé sur la branche `claude/explicabilite`, pas encore fusionné (correction 6) |
| 4 | Intervalle du LSTM non calibré | ouvert ; travail lancé le 2026-12-09 sur une autre branche, PR à venir |
| 5 | Seuil d'alerte non choisi | fermé par l'ADR-0013 (30 cycles) |
| 6 | Tableau de bord autonome | inchangé (Phase 6, bonus) |
| 7 | Definition of Done | document validé par Benjamin ; résumé vulgarisé pour Notion non rédigé |
