# Q : Qualification

**Question : le produit fonctionne-t-il dans les conditions réelles d'utilisation, et l'équipe l'accepte-t-elle ?**

Les conditions réelles, ici : la machine de démonstration (Windows), l'environnement Python réellement installé, le temps de réponse sur cette machine, et une panne combinée à une situation critique. Deux leçons du cours IVVQ guident cette lettre :

- **Ariane 5** : un composant validé dans un contexte (Ariane 4) a été réutilisé sans être re-testé dans le nouveau. Chez nous, le code et les modèles ont été écrits et entraînés sur Mac et vérifiés sous Linux, mais jamais essayés sous Windows avant le 2026-12-09. Ce premier essai a trouvé 10 anomalies, dont 3 majeures.
- **737 MAX / MCAS** : une panne d'un seul capteur, combinée à une situation réelle, n'avait jamais été testée.

[← Retour à l'index IVVQ](README.md)

## Bilan

| | Total | OK | Partiel | KO / échec attendu | Non fait |
|---|---|---|---|---|---|
| Tests automatiques | 7 (55 cas) | 7 (51 cas) | 0 | 4 cas en échec attendu ([ANO-02](anomalies.md)) | 0 |
| Fiches de test | 8 | 3 | 1 | 1 | 3 |

## Tests automatiques

Fichier : [`tests/ivvq/test_4_qualification.py`](../../../tests/ivvq/test_4_qualification.py). Lancement : `python -m pytest tests/ivvq/test_4_qualification.py -v`.

| Test | Ce qu'il prouve | Exigences | Résultat (2026-12-09, Windows) |
|---|---|---|---|
| QUA-A01 | **Ariane 5**. Aucun module propre à Unix n'est importé sans protection dans le code. Un second test prouve que le détecteur voit bien ce défaut sur un exemple fabriqué. | EX-16, EX-23 | Réussi, depuis la correction d'[ANO-01](anomalies.md) |
| QUA-A02 | **Ariane 5**. Chacun des 48 modèles versionnés, entraînés sur Mac, se relit sur cette plateforme avec le code du produit. | EX-16 | 44 réussis ; **4 échecs attendus** : les modèles XGBoost « sans origine » ne se relisent pas sous Windows ([ANO-02](anomalies.md)). Depuis le 2026-12-09, la marque est `xfail(strict=True, raises=XGBoostError)` : seule l'erreur connue de XGBoost est tolérée, une autre erreur (par exemple `ValueError` « Artefact d'un autre format ») reste rouge. Sous macOS, ces 4 modèles se relisent et le test réussit (les 55 cas réussis, mesure du 2026-12-09, commit `0d7a008`, voir l'[historique](campagnes.md)). Le résultat de cette ligne est celui de Windows, non relancé depuis ce changement |
| QUA-A03 | La machine a exactement les versions de bibliothèques figées (`requirements-lock.txt`, ADR-0009). | EX-16 | Échoué avant réinstallation (7 écarts, dont `torch` et `streamlit`), **réussi** après. Corrigé le 2026-12-09 : sous Linux, l'intégration continue installe `torch 2.15.0+cpu` (roue pour processeur seul), que le test refusait alors que pip la juge conforme à `torch==2.15.0` (PEP 440). Le test compare désormais la version publiée, sans l'étiquette locale ; une autre version reste refusée. |
| QUA-A04 | Préparer un moteur et prédire prend au plus 200 ms au 95e centile, pour chaque modèle. | EX-23 | Réussi, machine au repos : 107 à 193 ms selon le modèle ; LSTM retenu 169 ms ; Random Forest 193 ms, à 7 ms de la limite |
| QUA-A05 | **737 MAX / MCAS**. Moteur 34 (7 cycles restants), capteur le plus influent figé 30 vols avant la fin, puis les 3 plus influents : le modèle retenu reste-t-il en alerte ? | CO-29, EX-15 | Réussi : LSTM 6,0 → 8,0 → 12,1 cycles, XGBoost 4,2 → 9,0 → 26,9 ; toujours en alerte, sans désaccord entre les deux modèles |
| QUA-A06 | L'API démarre sur cette plateforme et répond sur `/sante` et `/docs`. | EX-20 | Réussi, statut « degrade » sous Windows (attendu, à cause d'ANO-02) |

## Fiches de test

État à jour du 2026-12-09 ; les verdicts de la première campagne sont dans l'[historique](campagnes.md).

| Fiche | Objectif (exigences) | Méthode | Étapes | Attendu | Obtenu | Verdict | Testeur, date |
|---|---|---|---|---|---|---|---|
| QUA-01 | Un tiers installe le projet seul (EX-16, document 313) | Démonstration | Un membre qui n'a pas codé suit le README et le kit 313 sur sa machine ; noter le temps et chaque blocage | Application lancée sans aide | Non fait : demande une personne | **NF** | À désigner |
| QUA-02 | Installation propre sous Windows (EX-16) | Test | Clone, environnement neuf, `pip install -r requirements-lock.txt` | Installation sans erreur | Code de sortie 0, 746 s, téléchargement compris | **OK** | Agent, 2026-12-09 |
| QUA-03 | **Ariane** : la suite de tests démarre sous Windows (EX-17) | Test | `python -m pytest` | Tous les tests sont collectés et exécutés | Avant correction : la collecte s'arrêtait, 0 test exécuté ([ANO-01](anomalies.md)). Après correction : 530 tests collectés et exécutés | **OK** | Agent, 2026-12-09 |
| QUA-04 | **Ariane** : la suite de tests passe sous Windows (EX-17) | Test | `python -m pytest tests` (hors `tests/ivvq`), environnement réinstallé | 0 échec | 507 réussis, **19 échoués**, 4 sautés, 24 min 41 s. Les 19 sont expliqués par des [anomalies](anomalies.md) : ANO-02 (9), ANO-03 (5), ANO-04 (1), ANO-05 (1), ANO-07 (1), ANO-10 (2, corrigée depuis). Aucun ne met en cause un calcul de RUL ou une métrique | **KO** | Agent, 2026-12-09 |
| QUA-05 | **Ariane** : mêmes résultats d'une machine à l'autre (EX-16) | Test | `tests/test_reference_plateforme.py`, `tests/test_evaluation_sous_jeu.py`, `scripts/rejouer_pour_le_jury.py` | Réussis, chiffre de XGBoost contrôlé | Réussis ; rejeu : LSTM 11,16 / 227,2, identique au rapport ; XGBoost 12,73 / 223,5, non contrôlé faute de référence Windows ([ANO-09](anomalies.md)) | **PARTIEL** | Agent, 2026-12-09 |
| QUA-06 | Répétition générale de la démonstration et plan B (document 314) | Démonstration | Sur le PC du 2026-12-17 : dérouler les scénarios du 314 devant l'équipe, chronométrés ; puis plan B : un modèle abîmé, l'API arrêtée, pas de réseau | Démo dans le temps, plan B fonctionnel | Non fait : demande l'équipe | **NF** | Équipe |
| QUA-07 | **MCAS** : panne de capteur sur un moteur proche de la panne (CO-29, EX-15) | Test | Moteur 34 de FD001, capteurs les plus influents figés 30 vols avant la fin | L'alerte part quand même | Fait par le test automatique QUA-A05 : alerte maintenue avec 1 et 3 capteurs figés | **OK** | Agent, 2026-12-09 |
| QUA-08 | Procès-verbal de recette (acceptation) | Inspection | L'équipe prononce chaque verdict de la [matrice de conformité](../matrice_conformite.md) et de ces fiches | Document signé | Non fait | **NF** | Équipe |
