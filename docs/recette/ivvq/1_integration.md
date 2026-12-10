# I : Intégration

**Question : les composants assemblés fonctionnent-ils ensemble ?**

Un composant peut marcher seul et casser une fois branché aux autres : format de fichier mal relu, port différent, nom de variable qui ne correspond pas. Les tests d'intégration font passer une donnée réelle d'un bout à l'autre de la chaîne.

[← Retour à l'index IVVQ](README.md)

## Bilan

| | Total | OK | Partiel | KO | Non fait |
|---|---|---|---|---|---|
| Tests automatiques | 4 | 4 | 0 | 0 | 0 |
| Fiches de test | 4 | 2 | 1 | 0 | 1 |

## Tests automatiques

Fichier : [`tests/ivvq/test_1_integration.py`](../../../tests/ivvq/test_1_integration.py). Lancement : `python -m pytest tests/ivvq/test_1_integration.py -v`.

Corrigé le 2026-12-09 : INT-A01 citait aussi SE-04 (tracer les prédictions et alertes) parmi ses exigences. Le commit `0d7a008` l'a retirée de la liste (le code du test n'a pas changé). SE-04 est désormais citée par VAL-A10 ([3_validation.md](3_validation.md)).

| Test | Ce qu'il prouve | Exigences | Résultat (2026-12-09, Windows) |
|---|---|---|---|
| INT-A01 | Le fichier d'un moteur proche de la panne (moteur 34 de FD001, 7 cycles restants) traverse toute la chaîne (lecture, prédiction, journal) et chaque alerte arrive dans la boîte de la GMAO simulée, avec le statut « alerte correcte ». | IH-07, CO-29, PA-03 | Réussi |
| INT-A02 | Des prédictions écrites au format du contrat (`src/contrat_predictions.py`) se relisent sans perte, et leurs métriques se recalculent à l'identique. L'écriture n'avait aucun test (document 312). | DO-05, CO-31 | Réussi |
| INT-A03 | Pour le même moteur, l'application, l'API en JSON et l'API par fichier téléversé donnent la même RUL, modèle par modèle. | EX-20, CO-31 | Réussi |
| INT-A04 | Les fichiers Docker s'emboîtent : même port partout, l'interface trouve l'API sous le nom que sa page lit, les sondes visent des adresses qui existent, l'image embarque les modèles. Contrôle statique : Docker n'a jamais été lancé sur ce poste. | EX-24 | Réussi. Modifié le 2026-12-09 : depuis la PR 25, le Dockerfile lance l'API en forme shell (`exec uvicorn ... --port ${PORT:-7860}`, avec `ENV PORT=7860`) et la sonde lit `PORT` ; le test lit les deux formes de `CMD` et vérifie en plus que `ENV PORT`, le défaut de `${PORT:-N}` et le défaut de la sonde égalent le port de `EXPOSE`. Réussi au commit `a5b16ef`. |

## Fiches de test

Fiches jouées par une personne ou par l'agent, avec un résultat observé. État à jour du 2026-12-09 ; les verdicts de la première campagne sont dans l'[historique](campagnes.md).

| Fiche | Objectif (exigences) | Méthode | Étapes | Attendu | Obtenu | Verdict | Testeur, date |
|---|---|---|---|---|---|---|---|
| INT-01 | Chaîne complète mesures → modèles → alerte → GMAO simulée (IH-07, CO-29, PA-03) | Démonstration | FD001, moteur 34 (vraie RUL 7), lecture jusqu'au vol 203, seuil 30 | Badge « ALERTE », alerte écrite dans la GMAO simulée | XGBoost 4,2, LSTM 6,0, CNN 1D 5,5 : trois badges « ALERTE » ; `sorties/journal/alertes_gmao.jsonl` : moteur 34, vol 203, statut « alerte correcte » | **OK** | Agent, 2026-12-09 |
| INT-02 | L'API répond comme l'application (EX-20, CO-31) | Test | `python scripts/verifier_api.py` | Appels en 200, mêmes RUL que l'application, code de sortie 0 | 8 appels en 200 ; moteur 1 de FD001 : XGBoost 119,62, LSTM 122,36, CNN 1D 116,68, égaux à l'écran. Mais **code de sortie 1** : le script plante en supprimant son dossier temporaire, encore ouvert par le serveur ([ANO-07](anomalies.md)). Mode sans origine : seul LightGBM répond ([ANO-02](anomalies.md)). L'égalité des RUL est aussi prouvée par INT-A03 | **PARTIEL** | Agent, 2026-12-09 |
| INT-03 | Remplacer un composant sans retoucher le reste (document 312) | Démonstration | `tests/test_remplacement.py` | Le remplaçant prédit, le contrat est respecté | Réussi, sauf le test de rédaction du rapport ([ANO-05](anomalies.md), défaut de l'outil de test, pas du produit) | **OK** | Agent, 2026-12-09 |
| INT-04 | Application et API assemblées par `docker compose up` (EX-24) | Démonstration | Lancer Docker Desktop, puis `docker compose up --build` | Application et API servies | Docker Desktop s'arrête au démarrage sur ce poste (moteur arrêté, `AppData\Local\Docker\run\sailor-ingest.sock` inaccessible). Non lancé. La cohérence des fichiers est vérifiée par INT-A04, pas leur exécution | **NF** | À refaire, membre de l'équipe |
