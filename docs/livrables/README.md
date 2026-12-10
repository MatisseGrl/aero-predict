# Documents à déposer (projet #PPE27-P-3462)

Les documents à déposer sont écrits avec Claude Code, sous la direction de membres de l’équipe, sans relecture par un membre à ce jour ; ils sont rédigés en Markdown dans ce dossier (voir l’état de chacun dans le tableau ci-dessous), puis convertis en PDF par [`scripts/generer_livrables.py`](../../scripts/generer_livrables.py). Le script écrit les PDF dans `docs/livrables/pdf/`, compte les pages et refuse un document trop long : un document hors format n'est pas comptabilisé par le jury.

## Les 15 documents

Limites et formats d'après la consigne « Dépôt des documents projet » de la soutenance. Pour un support de soutenance de 10 slides, la convention du dépôt est un document en orientation `paysage` avec `pages_max: 10` (une slide par page).

| N° | Intitulé officiel | Limite et format | Fichier source | État |
|---|---|---|---|---|
| 101 | Architecture fonctionnelle et état de l'art global | 2 pages max, template fonctionnel | `101_architecture_fonctionnelle_etat_de_l_art.md` | présent |
| 102 | Architecture technique et état de l'art composant | 2 pages max, big picture technique | `102_architecture_technique_etat_de_l_art_composant.md` | présent |
| 103 | Support de soutenance #1 | PDF ou PPT, 10 slides max | aucun : export PDF du support projeté, fourni par l'équipe | à fournir par l'équipe |
| 204 | Spécifications techniques et exigences testables | 2 pages max | `204_specifications_exigences_testables.md` | présent |
| 205 | Plan de validation / protocole de test | 2 pages max | `205_plan_de_validation.md` | présent |
| 206 | Choix des composants et preuves associées | 3 pages max | `206_choix_des_composants_et_preuves.md` | présent |
| 207 | Journal des risques techniques (à initier) | 2 pages max | `207_journal_des_risques_techniques.md` | présent |
| 208 | Architecture technique consolidée (à mettre à jour) | 2 pages max | `208_architecture_technique_consolidee.md` | présent |
| 209 | Support de soutenance | PDF ou PPT, 10 slides max | aucun : export PDF du support projeté, fourni par l'équipe | à fournir par l'équipe |
| 310 | Cahier de recette et matrice de conformité | 3 pages max (PDF ou tableur), annexe possible pour le détail | `310_cahier_de_recette_matrice_de_conformite.md` | présent |
| 311 | Tableau des indicateurs de performance et des objectifs | 1 page max | `311_indicateurs_de_performance.md` | présent |
| 312 | Dossier de qualité technique et d'intégration | 2 pages max | `312_qualite_technique_et_integration.md` | présent |
| 313 | Kit de transmission finalisé | 4 pages max + README | `313_kit_de_transmission.md` | présent |
| 314 | Fiche des scénarios de démonstration | 1 à 2 pages max | `314_scenarios_de_demonstration.md` | présent |
| 315 | Support de soutenance | PDF ou PPT, 10 slides max | `315_support_soutenance_finale.md` | présent |

Les documents 103 et 209 sont les supports réellement projetés aux soutenances 1 et 2 : ce ne sont pas des sources Markdown de ce dossier, mais des exports PDF que l'équipe fournit et nomme elle-même selon la règle ci-dessous (le préfixe de date est celui de la date de rédaction ; pour le 103, `20261001-` si la date de rédaction est celle de la soutenance 1, à confirmer par l'équipe). Aucun de ces fichiers n'existe dans le dépôt : sans eux, 13 documents sur 15 sont prêts, et l'équipe doit fournir les deux autres avant le dépôt du vendredi 2026-12-11. Le 315 (support de la soutenance finale) est écrit dans ce dossier (paysage, 10 pages, une diapositive par page) ; ses figures sont produites par [`scripts/generer_figures_livrables.py`](../../scripts/generer_figures_livrables.py) dans `docs/livrables/figures/`, sauf la courbe d'apprentissage de la diapositive 8, reprise de [`docs/figures/protocole_reseaux/`](../figures/protocole_reseaux/FD001_plis2000/courbe_apprentissage_FD001.png) (produite par `scripts/completer_protocole_reseaux.py`, jamais retouchée).

Les PDF de `docs/livrables/pdf/` sont versionnés avec leurs sources ; ils sont régénérés par le script, jamais modifiés à la main. Le fichier `docs/livrables/pdf/_empreintes.json` note, pour chaque PDF, l'empreinte SHA-256 de la source, de `_style.css`, du script et du PDF lui-même, avec le verdict de pages : le test `tests/test_livrables.py` échoue si l'un d'eux a changé depuis la génération (PDF périmé, retouché ou remplacé à la main, hors format) et indique la commande à lancer. Il échoue aussi si le dossier contient un PDF sans source, et si un code en police à chasse fixe est rogné dans un PDF (cas d'un chemin trop long dans une cellule de tableau : la coupure en fin de ligne n'y marche pas, seul ce test le détecte). Ce fichier n'est pas à déposer.

## Mode d'emploi

1. Copier l'en-tête de la section « Convention d'un document » en tête d'un nouveau fichier `docs/livrables/<NNN>_<nom_court>.md`.
2. Écrire le corps en Markdown ; le HTML simple est permis pour les schémas (classes dans [`_style.css`](_style.css)).
3. Citer chaque chiffre avec un lien relatif vers le fichier du dépôt qui le contient.
4. Générer un document : `python scripts/generer_livrables.py 310` (tous les documents : sans argument).
5. Lire le tableau affiché : pages obtenues, maximum, nom du PDF, verdict. Le code de sortie est 1 si un document dépasse.
6. Vérifier le PDF à l'œil dans `docs/livrables/pdf/` (tableaux non coupés, schémas lisibles).
7. Lancer `python -m pytest tests/test_livrables.py` : en-têtes, numéros, textes d'attente, caractères invisibles, liens relatifs, nombre de pages, PDF à jour par rapport à sa source, à `_style.css` et au script, absence de code rogné, absence de PDF en trop, tableau du présent README. Ces tests n'écrivent rien sous `docs/` (le contrôle des pages génère dans un dossier temporaire).
8. Committer ensemble la source et son PDF régénéré (le script le rappelle en fin d'exécution), puis déposer uniquement les PDF de `docs/livrables/pdf/`, sans les renommer et sans `_empreintes.json`.

## Convention d'un document

```yaml
---
numero: 310
titre: Cahier de recette et matrice de conformité
pages_max: 3
date_redaction: 2026-12-08
orientation: portrait
---
```

`orientation` est facultative (`portrait` par défaut, ou `paysage`). Le nom du fichier est `<NNN>_<nom_court>.md` (minuscules, chiffres et `_`), avec `NNN` égal à `numero`. Le script ajoute lui-même, en tête du PDF, le bandeau : projet Aero Predict #PPE27-P-3462, numéro et titre, date de rédaction, « document de travail de l'équipe ».

## Outils requis

- `pandoc` (Markdown vers HTML) : `brew install pandoc`.
- Google Chrome (impression PDF sans interface) : emplacement macOS par défaut, ou variable d'environnement `CHROME_BIN`.
- `pdfinfo` (comptage des pages) : `brew install poppler`.
- Python 3, bibliothèque standard seulement. Si un outil manque, le script s'arrête avec le code 1 et nomme l'outil à installer ; le test de pages se saute alors.

## Règle de nommage et date limite

Consigne de dépôt : chaque document est au format PDF, nommé `AAAAMMJJ-<numéro du projet>-#<numéro du document sur 3 caractères>.pdf`, où `AAAAMMJJ` est la date de rédaction (pour deux documents sur le même sujet, la date la plus récente fait foi). Pour ce projet : `AAAAMMJJ-#PPE27-P-3462-#NNN.pdf`, par exemple `20261208-#PPE27-P-3462-#310.pdf`. Le script construit ce nom à partir de `date_redaction`.

Les documents sont à transmettre sur la plateforme au plus tard le **vendredi 11 décembre 2026**. Un document au mauvais format, avec le mauvais nom ou remis en retard n'est pas comptabilisé dans la notation.
