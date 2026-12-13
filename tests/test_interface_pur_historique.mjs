// Script de test Node des fonctions pures de api/interface/js/pur_historique.js (lancé par tests/test_interface_historique.py).
// Aucun paquet npm : seulement le module « node:assert » fourni avec Node. Affiche « ok » si tout passe.
import assert from "node:assert/strict";
import {
  libelleOrigine, libelleMode, formaterDate, regrouperParModele, pointsDeBande, serieAvecBande, bornesGraphique,
  ajouterPage, pageSuivanteAttendue, seuilsEnregistres, resumerModeles, messageErreurHistorique, PAGES_MAXIMALES,
} from "./pur_historique.mjs";

// Fabrique une prédiction comme l'API la renvoie.
function prediction(cycle, cle, rul, bas, haut) {
  return {
    id_prediction: cycle, cycle: cycle, rul_predite: rul, borne_basse: bas, borne_haute: haut,
    modele: { cle: cle, nom: "Modèle " + cle, mode: "sans_origine", sous_jeu: "FD001", empreinte_fichier: "ab12", commit: "18beb6a" },
  };
}

// ---- libellés ----
assert.equal(libelleOrigine("test_nasa"), "moteur de test NASA");
assert.equal(libelleOrigine("fichier"), "fichier déposé");
assert.equal(libelleOrigine("flux_simule"), "flux simulé");
assert.equal(libelleOrigine("autre_chose"), "autre_chose");
assert.equal(libelleMode("sans_origine"), "sans origine");
assert.equal(libelleMode("origine_connue"), "origine connue");
assert.equal(libelleMode("mode_inconnu"), "mode inconnu");

// ---- date : fuseau fixé, jamais « Invalid Date » ----
const date = formaterDate("2026-12-10T05:49:46.446+00:00", "UTC");
assert.ok(date.includes("2026") && date.includes("05:49"), date);
assert.equal(formaterDate(null), "—");
assert.equal(formaterDate("pas une date"), "—");
assert.equal(formaterDate(""), "—");

// ---- regroupement par modèle : trié par cycle, lstm d'abord ----
const preds = [
  prediction(3, "xgboost", 60, null, null),
  prediction(2, "lstm_sans_origine", 90, 80, 100),
  prediction(1, "lstm_sans_origine", 95, 85, 105),
  prediction(1, "xgboost", 70, null, null),
  prediction(3, "lstm_sans_origine", 85, 70, 100),
];
const series = regrouperParModele(preds);
assert.equal(series.length, 2);
assert.equal(series[0].cle, "lstm_sans_origine");
assert.deepEqual(series[0].points.map((p) => p.x), [1, 2, 3]);
assert.deepEqual(series[1].points.map((p) => p.x), [1, 3]);
assert.equal(series[1].points[0].bas, null);
assert.deepEqual(regrouperParModele([]), []);

// ---- bande : seulement les points avec les deux bornes, bas ramené à 0 ----
assert.equal(pointsDeBande(series[1]).length, 0);
assert.equal(serieAvecBande(series).cle, "lstm_sans_origine");
assert.equal(serieAvecBande([series[1]]), null);
const negatif = regrouperParModele([prediction(1, "m", 5, -3, 12)]);
assert.deepEqual(pointsDeBande(negatif[0]), [{ x: 1, bas: 0, haut: 12 }]);

// ---- bornes : échelle minimale 125, multiple de 25, seuil gardé visible ----
assert.deepEqual(bornesGraphique(series, 30), { xmin: 1, xmax: 3, ymax: 125 });
assert.equal(bornesGraphique(regrouperParModele([prediction(1, "m", 140, 120, 160)]), 30).ymax, 175);
assert.deepEqual(bornesGraphique([], 30), { xmin: 1, xmax: 2, ymax: 125 });

// ---- pagination : on ajoute les pages bout à bout, la première donne l'en-tête ----
const page1 = { moteur: { id_moteur: 7 }, nb_lectures: 600, nb_predictions_total: 4, nb_cycles_total: 2, predictions: [preds[0]], alertes: [{ seuil: 30 }], statuts: [{ noms: "a", statut: "réel", source: "s" }], cycle_suivant: 501 };
const page2 = { moteur: { id_moteur: 7 }, predictions: [preds[1], preds[2]], alertes: [], cycle_suivant: null };
let cumul = ajouterPage(null, page1);
assert.equal(cumul.pages, 1);
assert.equal(pageSuivanteAttendue(page1, cumul.pages), true);
cumul = ajouterPage(cumul, page2);
assert.equal(cumul.predictions.length, 3);
assert.equal(cumul.alertes.length, 1);
assert.equal(cumul.pages, 2);
assert.equal(cumul.nb_lectures, 600);
assert.equal(pageSuivanteAttendue(page2, cumul.pages), false);
// limite de sécurité : l'API annonce encore une suite, mais on s'arrête
assert.equal(pageSuivanteAttendue(page1, PAGES_MAXIMALES), false);
// ajouterPage n'a pas modifié le tableau de la première réponse
assert.equal(page1.predictions.length, 1);

// ---- seuils enregistrés : aucun sans alerte ; plusieurs seuils sont tous rendus (jamais le seul premier), triés, sans doublon ----
assert.deepEqual(seuilsEnregistres([]), []);
assert.deepEqual(seuilsEnregistres([{ seuil: 25 }]), [25]);
assert.deepEqual(seuilsEnregistres([{ seuil: 60 }, { seuil: 30 }, { seuil: 60 }]), [30, 60]);

// ---- précision des modèles ----
const resume = resumerModeles(preds);
assert.equal(resume.length, 2);
assert.equal(resume[0].cle, "lstm_sans_origine");
assert.equal(resume[0].nb_predictions, 3);
assert.equal(resume[0].commit, "18beb6a");
assert.equal(resume[1].nb_predictions, 2);

// ---- messages d'erreur : ce qui s'est passé et quoi faire ----
assert.ok(messageErreurHistorique(0, "x", "liste").includes("Actualiser"));
assert.equal(messageErreurHistorique(401, "Clé exigée.", "liste"), "Clé exigée.");
assert.ok(messageErreurHistorique(404, "x", "moteur").includes("n'est pas dans la base"));
assert.ok(messageErreurHistorique(422, "hors bornes.", "moteur").includes("hors bornes."));
assert.ok(messageErreurHistorique(500, "Erreur interne.", "liste").includes("Erreur interne."));

console.log("ok");
