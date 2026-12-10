# Historique des campagnes de test

Ce fichier garde, dans l'ordre, chaque campagne et chaque lancement, avec ses chiffres. Les fichiers par lettre donnent l'état **actuel** ; ici, rien n'est effacé.

[← Retour à l'index IVVQ](README.md)

## Conditions d'essai

| Élément | Valeur |
|---|---|
| Machine | Windows 11 Famille 10.0.26200, x86_64, 16 cœurs logiques, 31,9 Go de mémoire |
| Version testée | commit `93dccd6` (première campagne), puis la branche `docs/maj-phase-5` |
| Environnement A : installation neuve | `git clone`, `py -3.14 -m venv`, `pip install -r requirements-lock.txt` dans un dossier temporaire. Python 3.14.0 (le protocole cite 3.13.9, non installé sur ce poste ; l'image Docker utilise 3.13) |
| Environnement B : poste de l'équipe | `.venv` du dépôt, Python 3.14.0 ; non conforme au fichier figé jusqu'à sa réinstallation (étape 6) |
| Navigateur | navigateur intégré de l'application Claude, application lancée par `streamlit run app/tableau_de_bord.py` |

## 2026-12-09, dans l'ordre

1. **Première campagne de fiches**, jouée par un agent, sans testeur humain, environnements A et B. Les fiches étaient numérotées V-01 à V-18. Elles ont été renumérotées ensuite par lettre (INT-, VER-, VAL-, QUA-). Verdicts de cette campagne :

   | Fiche | Ancien n° | Verdict | Fiche | Ancien n° | Verdict |
   |---|---|---|---|---|---|
   | INT-01 | V-03b | OK | VER-08 | V-11 | OK |
   | INT-02 | V-14 | PARTIEL | VER-09 | V-12 | PARTIEL |
   | INT-03 | V-15 | OK | VER-10 | V-16 | OK (fonction), KO (environnement B) |
   | INT-04 | V-18 | NF | VER-11 | V-17 | PARTIEL |
   | VER-01 | V-03a | OK | VER-12 | V-05 | NF |
   | VER-02 | V-03c | KO | QUA-01 | V-01 | NF |
   | VER-03 | V-03d | OK | QUA-02 | V-02a | OK |
   | VER-04 | V-07 | OK | QUA-03 | V-02b | KO |
   | VER-05 | V-08 | PARTIEL | QUA-04 | V-02c | KO |
   | VER-06 | V-09 | OK | QUA-05 | V-13 | PARTIEL |
   | VER-07 | V-10 | OK | QUA-06 | V-04 | NF |

   Les fiches VAL-01 à VAL-06 et QUA-07, QUA-08 ont été ajoutées ensuite, non jouées. Anomalies trouvées : ANO-01 à ANO-09.

2. **Suite complète, environnement B** (`pytest --ignore=tests/test_mesures.py`, à cause d'ANO-01) : 455 réussis, 27 échoués, 11 sautés, 1 419 s. Échecs : ANO-06 (9), ANO-02 (9), ANO-03 (5), ANO-01 (1), ANO-04 (1), ANO-05 (1), modèles de FD003 incomplets sur ce poste (1). Environnement A : 376 réussis, 17 échoués, 100 sautés (modèles à arbres absents), 347 s.

3. **Contre-vérification** par une seconde session : ANO-01, ANO-02, ANO-04, ANO-06 et ANO-08 reproduites. Pour ANO-02, l'empreinte du fichier sur le disque est égale à celle de git : le fichier n'est pas abîmé.

4. **Correction d'ANO-01**, puis création de la suite automatique `tests/ivvq/` (28 tests, 89 cas), écrite par quatre sessions d'agent en parallèle, relue et lancée par une cinquième. Premier lancement : 81 réussis, 6 échecs attendus, **2 échecs** : QUA-A03 (7 écarts d'environnement) et QUA-A04 (latence de 163 à 336 ms au 95e centile selon le modèle, mesurée **pendant** la régénération des modèles sur la même machine).

5. **Régénération** des modèles et des prédictions (`python scripts/preparer_demo.py`, environnement B encore non conforme) : code 0 ; les réseaux redonnent exactement les RUL du calcul de nuit (RMSE 22,38, 13,30, 23,75 sur FD002 à FD004) ; la prédiction en direct égale le précalculé à 1,4e-14 près, pour chaque modèle des 4 sous-jeux.

6. **Réinstallation** du `.venv` : `pip install -r requirements-lock.txt` (correction d'ANO-06).

7. **Suite IVVQ, second lancement** : 83 réussis, 6 échecs attendus, **0 échec**, 1 min 30. Latence au repos, 95e centile : référence naïve 108 ms, Random Forest 193 ms, XGBoost 115 ms, LightGBM 107 ms, LSTM 169 ms, CNN 1D 155 ms.

8. **Suite complète, environnement réinstallé** (`pytest tests`, hors `tests/ivvq`, 24 min 41 s) : 507 réussis, 19 échoués, 4 sautés. Échecs : ANO-02 (9), ANO-03 (5), ANO-04 (1), ANO-05 (1), ANO-07 (1) et **2 dus à une nouvelle anomalie, ANO-10**, cachée jusque-là par ANO-01. Plus aucun échec dû à ANO-06.

9. **Correction d'ANO-10**, puis rejeu réel pour le jury sous Windows (`python scripts/rejouer_pour_le_jury.py`) : code 0, « Aucun écart », LSTM 11,16 / 227,2 identique au rapport, XGBoost 12,73 / 223,5 sans verdict (ANO-09), latence au 95e centile 112 ms (LSTM) et 73 ms (XGBoost), durée 61 s (8 s sur le Mac de l'archive).

## 2026-12-09, macOS

Ajouté le 2026-12-09, sous macOS. Les campagnes Windows ci-dessus ne sont pas modifiées. Ces deux campagnes ont été lancées par des agents (Claude Code), sans testeur humain.

### Conditions d'essai

| Élément | Valeur |
|---|---|
| Machine | macOS 26, Apple M5 Pro |
| Artefacts | présents (modèles à arbres, sorties, réseaux versionnés) |
| Branche | `docs/maj-phase-5` (PR 20), puis `claude/ivvq-validation-unifiee`, empilée sur la PR 20 |

### Campagne macOS 1 : la PR 20 telle quelle

Version testée : commit `63c33b0`, avant les changements ci-dessous.

| Lancement | Résultat |
|---|---|
| `pytest tests/ivvq` | 87 réussis, 2 échecs attendus (VAL-A02 sur FD004, VAL-A04), 0 échec, 12 s |

### Campagne macOS 2 : après les changements

Changements des commits `bddb737` à `80cda8d` : nouveau fichier `tests/ivvq/test_3_validation_scenarios_314.py` (VAL-A10 à VAL-A17, dont deux contrôles négatifs) ; VAL-A01 et VAL-A02 recalculent la décision d'alerte dans le test ; VAL-A02 et VAL-A03 passent par l'inférence du produit au lieu de CSV archivés ; nouveau cas LSTM de VAL-A03 ; échecs attendus à état exact écrit en dur ; VAL-A05 refondé sur la validation croisée ; VAL-A06 vérifie le sous-jeu détecté ; seuil de 54 écrit en dur dans VAL-A08 ; VAL-A09 déclaré garde-fou de régression ; QUA-A02 en `raises=XGBoostError` ; INT-A01 sans SE-04 ; des tests IVVQ cités dans la colonne `tests` de `docs/exigences/exigences.csv`.

Origine : une relecture par un agent a cassé le produit exprès (mutants). Elle a trouvé que VAL-A02, VAL-A03 et VAL-A05 restaient verts sans aucun modèle (ils lisaient des archives), que VAL-A01 jugeait avec la fonction même du produit, et que les échecs attendus avalaient les plantages. Ces points sont corrigés.

Commit `0d7a008` :

| Lancement | Résultat |
|---|---|
| `pytest tests` (machine chargée) | 636 réussis, 4 échecs attendus, 0 échec, 0 sauté, 496 s |
| dont `tests/ivvq` | 100 réussis, 4 échecs attendus (I 4, V 17, Validation 13 + 4 échecs attendus, scénarios 11, Q 55) |
| copie du dépôt sans artefacts | 470 réussis, 120 sautés, 3 échecs attendus, 0 échec |

Les 4 échecs attendus : VAL-A02 sur FD004 (48/53), VAL-A03 du LSTM sur FD003 (1 moteur sur 20, moteur 3) et sur FD004 (1 moteur sur 53, moteur 77), VAL-A04.

Rappel de l'alerte par le produit : FD001 25/25, FD002 61/61, FD003 19/20, FD004 48/53.

Commit `80cda8d` (correctifs de relecture : échecs attendus exacts, badges écrits en dur, référence « sans origine » indépendante ; VAL-A05 sans compréhension de liste, règle 3 d'`AGENTS.md`) : `pytest tests` 640 tests, 636 réussis, 4 échecs attendus, 0 échec, 0 sauté, 408 s ; `pytest tests/ivvq` seul 100 réussis, 4 échecs attendus, 151 s ; copie du dépôt sans artefacts : 470 réussis, 120 sautés, 3 échecs attendus, 0 échec, 127 s. Matrice de conformité régénérée sur ce commit : 57 satisfaites, 16 partiellement, 6 non satisfaites, 1 non testée (inchangé), 28 lignes citant des tests IVVQ.

Non fait : aucun lancement sous Windows de la version modifiée ; aucune relecture par un membre de l'équipe.

### Campagne macOS 3 : après fusion de la branche de la finale

Ajoutée le 2026-12-09. La branche de la finale (tête `3699aff`, avec les PR 19, 21 à 25 et 27) est fusionnée dans celle de la PR 20 (commit `c06c945`). Lancée par un agent (Claude Code), sans testeur humain.

Avant correction, 3 échecs, avec et sans artefacts :

| Test | Cause | Nature |
|---|---|---|
| INT-A04 | La PR 25 lance l'API en forme shell (`CMD exec uvicorn ... --port ${PORT:-7860}`, `ENV PORT=7860`) ; le test ne lisait que la forme exec `CMD [...]` | test périmé ; l'assemblage reste cohérent (vérifié par une copie du test qui lit la forme shell) |
| VAL-A03 du LSTM, FD003 | La PR 24 calibre l'intervalle du LSTM : le moteur 3 (vraie RUL 27) n'est plus laissé passer (borne basse 30,91 devenue 23,19) | amélioration signalée par l'échec attendu à état exact |
| VAL-A03 du LSTM, FD004 | Même cause : le moteur 77 (vraie RUL 25) n'est plus laissé passer (borne basse 33,86 devenue 25,66) | amélioration signalée par l'échec attendu à état exact |

Correction, commit `a5b16ef` (décision de l'équipe du 2026-12-09) : INT-A04 lit les deux formes de `CMD` et ajoute trois contrôles de port ; VAL-A03 du LSTM exige 0 moteur dangereux manqué sur les 4 sous-jeux, sans exception tolérée. Coût de la borne basse publié dans [3_validation.md](3_validation.md) : 38 fausses alertes sur 548 moteurs sains, contre 14 avant la PR 24 et 8 sur la RUL prédite seule.

| Lancement (commit `a5b16ef`) | Résultat |
|---|---|
| `pytest tests` avec artefacts | 828 tests : 826 réussis, 2 échecs attendus (VAL-A02 FD004, VAL-A04), 0 échec, 0 sauté, 411 s |
| dont `tests/ivvq` | 102 réussis, 2 échecs attendus |
| copie du dépôt sans artefacts | 649 réussis, 131 sautés, 1 échec attendu, 0 échec, 132 s |

Matrice de conformité régénérée sur `a5b16ef` : 57 satisfaites, 16 partiellement, 6 non satisfaites, 1 non testée (inchangé), 828 tests dont 2 échecs attendus.

Non fait : aucun lancement sous Windows ; aucune relecture par un membre de l'équipe.
