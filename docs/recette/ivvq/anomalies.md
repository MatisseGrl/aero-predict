# Anomalies relevées

Défauts trouvés par les tests IVVQ, numérotés dans l'ordre de leur découverte. Une anomalie corrigée reste dans la liste, avec sa correction : la liste garde la trace de ce qui a été trouvé.

[← Retour à l'index IVVQ](README.md)

## Bilan

| Statut | Nombre | Anomalies |
|---|---|---|
| Corrigée | 3 | ANO-01, ANO-06, ANO-10 |
| Ouverte | 7 | ANO-02 (majeure), ANO-03, ANO-04, ANO-05, ANO-07, ANO-08, ANO-09 |

## Liste

| ID | Gravité | Constat | Effet | Statut | Correction ou piste |
|---|---|---|---|---|---|
| ANO-01 | Bloquante (Windows) | `scripts/mesurer_performances.py` faisait `import resource`, un module qui n'existe que sous Unix | `python -m pytest` ne démarrait pas sous Windows : 0 test exécuté | **Corrigée** le 2026-12-09 | Import conditionnel ; la mémoire maximale n'est pas mesurée sous Windows. Protégée par QUA-A01 |
| ANO-02 | Majeure | Les 4 fichiers `models/sans_origine/*__xgboost_sans_origine.joblib` ne se relisent pas sous Windows (`XGBoostError input stream corrupted`, XGBoost 3.4.1, version figée), alors que le fichier sur le disque est identique à git (empreinte `7b2df28` pour FD001) | En mode sans origine, seul LightGBM répond (API et page « Estimer ») ; `/sante` dit « degrade » ; 9 tests de `tests/` échouent | **Ouverte** | Sauvegarder le modèle au format natif de XGBoost (`save_model`, JSON ou UBJ) plutôt que dans le `.joblib`, puis vérifier sur les trois plateformes. Module de Benjamin ; cause exacte non établie |
| ANO-03 | Mineure (tests) | 5 tests créent un lien symbolique vers `models/04h` | `WinError 1314` sans le mode développeur de Windows | **Ouverte** | Copier le dossier, ou sauter le test sous Windows sans ce privilège |
| ANO-04 | Mineure (tests) | `core.autocrlf=true` convertit les sources Markdown en fins de ligne Windows à l'extraction | `tests/test_livrables.py::test_chaque_document_a_son_pdf_a_jour` voit le PDF 101 « périmé » alors que la source est inchangée | **Ouverte** | `.gitattributes` (`*.md text eol=lf`), ou empreinte calculée après normalisation des fins de ligne |
| ANO-05 | Mineure (tests) | Le rapport de `tests/test_remplacement.py` ne remplace pas les chemins Windows (`\`) | 1 test échoue | **Ouverte** | Normaliser les séparateurs avant le remplacement |
| ANO-06 | Majeure pour la démonstration | Le `.venv` du poste ne suivait pas `requirements-lock.txt` : 7 écarts, dont `torch` 2.14.0 au lieu de 2.15.0, `streamlit` 1.64.0 au lieu de 1.66.1, `fastapi` 0.141.1 au lieu de 0.165.2 | Bouton « Saboter les vols futurs » en exception dans le navigateur ; 9 tests de l'application en échec | **Corrigée** le 2026-12-09 sur ce poste | `pip install -r requirements-lock.txt`. Détectée désormais par QUA-A03. Le bouton reste à rejouer dans le navigateur (VER-02) |
| ANO-07 | Mineure (Windows) | `scripts/verifier_api.py` supprime le journal alors que le serveur le tient encore ouvert | Code de sortie 1 après des vérifications réussies ; même mécanisme dans 1 test de `tests/test_mesures.py` | **Ouverte** | Arrêter le serveur avant le nettoyage, ou `ignore_cleanup_errors=True` |
| ANO-08 | Mineure (outil) | `.claude/launch.json` annonce le port 5500, Streamlit écoute sur 8501 | Aperçu de l'application ouvert sur une page vide | **Ouverte** | Ajouter `--server.port 5500`, ou annoncer 8501 |
| ANO-09 | Mineure | Aucune référence XGBoost pour Windows dans `REFERENCES_XGBOOST_FINAL_PAR_PLATEFORME` (ADR-0011) | Le chiffre de XGBoost sur FD001 n'est pas contrôlé sous Windows (12,73 / 223,5 mesurés, sans verdict) | **Ouverte** | Mesurer et ajouter la référence Windows |
| ANO-10 | Majeure pour la démonstration | `scripts/rejouer_pour_le_jury.py` appelait `os.getloadavg`, qui n'existe pas sous Windows. Le défaut était caché par ANO-01 : les tests qui le révèlent ne s'exécutaient pas | Le rejeu devant le jury s'arrêtait sous Windows, à la fin de sa partie sur la latence | **Corrigée** le 2026-12-09 | La charge de la machine est affichée « non disponible » sous Windows. Rejeu réel ensuite : code 0, « Aucun écart », 61 s |

## Limites connues, hors anomalies

- `scripts/mesurer_performances.py` et `scripts/essayer_remplacement.py` appellent encore `os.getloadavg` sans protection. Ce sont des outils de mesure, hors démonstration : ils restent réservés à Unix.
- Sous Windows, le rejeu pour le jury affiche « cohérence hors plage » face à l'archive de latence : ce poste est 7 à 10 fois plus lent que le Mac de l'archive. Ce n'est pas un écart à l'objectif de 200 ms, qui est tenu.
- L'intégration continue ne tourne que sous Linux : une régression propre à Windows ne serait vue que par un lancement à la main.
