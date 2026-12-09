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

La Phase 4 a retenu comme modèle principal **l'ensemble de 5 LSTM** (moyenne de 5 réseaux, graines 42 à 46), avec des réserves écrites pour FD003 et FD004 ([`04_evaluation.md`](04_evaluation.md), section 5). Le périmètre livré pour la soutenance finale est fixé par l'[ADR-0010](decisions/0010-perimetre-de-la-livraison-finale.md), statut « Proposée » : explicabilité par les contributions natives des arbres, intervalle, journal, alertes vers une GMAO simulée, page d'exploration des signaux.

## 2. Méthode et résultats : explicabilité

### 2.1 Méthode retenue : valeurs de Shapley des arbres, calculées par XGBoost et LightGBM

Code : [`src/explicabilite.py`](../src/explicabilite.py). Le paquet `shap` n'est pas utilisé : XGBoost et LightGBM calculent eux-mêmes les valeurs de Shapley exactes de leurs arbres (`pred_contribs=True` pour XGBoost, `pred_contrib=True` pour LightGBM). Raison écrite dans l'[ADR-0010](decisions/0010-perimetre-de-la-livraison-finale.md) : « sans nouvelle dépendance ».

Exemple chiffré (docstring du module) : valeur de base 100 cycles ; `sensor_11` contribue −30 ; `sensor_4` −12 ; le numéro de cycle +5 ; les autres variables ensemble +2. Total : 100 − 30 − 12 + 5 + 2 = 65 cycles, soit la RUL prédite.

Sur FD001, le modèle à arbres lit 31 variables ([`04_evaluation.md`](04_evaluation.md), section 3.3) : 15 capteurs lissés, leurs 15 écarts à l'état initial (`sensor_XX_ecartinit_20`) et `time_cycles`. Pour parler en capteurs, les contributions des variables issues d'un même capteur sont additionnées (`regrouper_par_capteur`), ce qui conserve l'additivité. Chaque capteur est affiché avec sa grandeur physique (Saxena et al., 2008, tableau 2), par exemple `sensor_11` : pression statique en sortie du compresseur haute pression.

L'importance globale d'un sous-jeu est la moyenne, sur les moteurs de test au dernier cycle observé, de la valeur absolue de la contribution de chaque capteur. Le test sert ici à décrire un modèle déjà entraîné, jamais à le choisir (exigence EX-10).

### 2.2 Vérifications

- **Additivité** (base + somme des contributions = prédiction) : testée à 1e-3 cycle près dans [`tests/test_explicabilite.py`](../tests/test_explicabilite.py), sur un petit modèle entraîné dans le test (`test_additivite_sur_un_petit_modele_entraine_ici`) et sur les vrais modèles, 2 moteurs × 4 cycles par sous-jeu (`test_additivite_sur_les_vrais_modeles`). Écart maximal mesuré : 1,15e-4 cycle sur 288 décompositions ([`STATUS.md`](STATUS.md), lot 3 du 2026-12-08).
- **Modèle sans contributions natives** (Random Forest, réseaux) : la fonction renvoie le message « non disponible pour ce modèle », pas une exception (`test_modele_sans_contributions_donne_un_message_et_pas_une_exception`, `test_random_forest_charge_donne_le_message`).
- **Page de l'application** : `test_page_expliquer_une_prediction`.

### 2.3 Résultats

D'après le lot 3 du 2026-12-08 de [`STATUS.md`](STATUS.md) : `sensor_11` est le premier capteur au classement global sur les 4 sous-jeux, et le numéro de cycle (`time_cycles`) est entre le 2e et le 4e rang. Ce classement est recalculé à l'ouverture de la page « Expliquer une prédiction ». Il n'est **archivé dans aucun fichier versionné** (pas de CSV ni de figure dans `docs/resultats/`) : on ne peut pas le relire sans relancer l'application et les modèles.

## 3. Méthode et résultats : tableau de bord

Application Streamlit locale, lancée par `streamlit run app/tableau_de_bord.py` ([`app/tableau_de_bord.py`](../app/tableau_de_bord.py)). Les modèles à arbres (`.joblib`) ne sont pas versionnés : sur un clone propre, `python scripts/preparer_demo.py` les régénère d'abord.

| Page | Fichier | Ce qu'elle montre | Exigence du cahier des charges |
|---|---|---|---|
| Tester un moteur (page par défaut) | [`app/vues/prediction_en_direct.py`](../app/vues/prediction_en_direct.py) | Un moteur de test reçoit ses cycles un par un ; à chaque cycle t, chaque modèle coché prédit la RUL à partir des seules mesures 1..t ; la vraie RUL reste cachée jusqu'au bouton « Révéler ». Chaque carte affiche la RUL prédite, son intervalle, sa couverture mesurée et l'alerte. Section « Preuve en direct » : saboter les vols futurs ne change pas la prédiction. | Courbe de dégradation en temps réel simulé, intervalle, alertes |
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
2. **Le paquet `shap` n'est pas utilisé.** Le cahier des charges ([section 7](cahier_des_charges.md)) le liste dans la stack, et l'exigence PA-02 est « partiellement satisfaite » pour cette raison ([`matrice_conformite.md`](recette/matrice_conformite.md)). L'ADR-0010 qui justifie ce choix est « Proposée », pas acceptée.
3. **Classement global non archivé** (section 2.3) : il manque un fichier versionné et une figure par sous-jeu, relisibles sans relancer l'application.
4. **Intervalle du LSTM non calibré** (section 3.1) : couverture de 19 à 48 % au lieu des 90 % visés pour les arbres. Le cahier demande un « intervalle de confiance de la RUL » ; pour le modèle retenu, ce qui est affiché n'en est pas un.
5. **Seuil d'alerte non choisi** (section 3.2) : 30 cycles est une hypothèse. Benjamin a écrit le 2026-12-09 `scripts/completer_protocole_reseaux.py` (commit `15c7df1`), qui choisit ce seuil en validation pour les 5 LSTM. Les résultats ne sont pas encore committés à la date de rédaction.
6. **Tableau de bord encore autonome** : sauf la page « Estimer un nouveau moteur », il calcule tout lui-même dans un seul processus. Le passage en client de l'API et de la base relève de la Phase 6 (bonus), où aucune base n'existe.
7. **Definition of Done** : validation par l'équipe non faite ; résumé vulgarisé pour Notion non rédigé.

## 5. Décisions et compromis

- **Contributions natives des arbres plutôt que le paquet `shap`** ([ADR-0010](decisions/0010-perimetre-de-la-livraison-finale.md), « Proposée ») : aucune dépendance de plus, valeurs exactes pour les arbres, additivité vérifiée par les tests. Coût : rien pour les réseaux, donc rien pour le modèle retenu.
- **Contributions regroupées par capteur** : plus lisibles pour un jury (« sensor_11 » plutôt que « sensor_11 » + « sensor_11_ecartinit_20 »). Coût : on ne voit plus si c'est la valeur lissée ou l'écart à l'état initial qui pèse.
- **Enveloppe des 5 LSTM comme intervalle** : réutilise des réseaux déjà entraînés, sans calcul de plus. Coût : non calibrée, couverture mesurée faible, et publiée telle quelle.
- **Seuil d'alerte unique de 30 cycles** pour tous les modèles et sous-jeux, en attendant un choix en validation.

## 6. Limites

- Une contribution dit **ce que le modèle a utilisé, pas ce qui cause la panne**. Deux capteurs qui dérivent ensemble se partagent la contribution ([`src/explicabilite.py`](../src/explicabilite.py), docstring, « Limites »).
- Le numéro de cycle (`time_cycles`) est parmi les premiers contributeurs : une part de la prédiction vient de l'âge du moteur, pas de son état mesuré.
- L'application est une démonstration locale à un seul utilisateur, sans authentification (SE-01 et SE-02 non satisfaites, [`matrice_conformite.md`](recette/matrice_conformite.md)).
- Les données sont simulées (C-MAPSS) : les capteurs les plus influents valent pour ce simulateur, pas pour un moteur réel.
