// Script de test Node des fonctions pures de api/interface/js/pur_banc.js (lancé par tests/test_interface_banc.py).
// Aucun paquet npm : seulement le module « node:assert » fourni avec Node.
import assert from "node:assert/strict";
import {
  SOUS_JEUX_BANC, CLE_MODELE_RETENU, SEUIL_BANC, tirerDansListe, calculerEcart, moyenneErreursAbsolues,
  familleDeLaCle, regrouperModeles, rmseArchiveDuModeleRetenu, depasseLePlafond,
} from "./pur_banc.mjs";

// ---- les quatre sous-jeux et leur description ----
assert.equal(SOUS_JEUX_BANC.length, 4);
assert.equal(SOUS_JEUX_BANC[0].nom, "FD001");
assert.equal(SOUS_JEUX_BANC[0].description, "1 régime de vol, 1 mode de panne");
assert.equal(SOUS_JEUX_BANC[1].description, "6 régimes de vol, 1 mode de panne");
assert.equal(SOUS_JEUX_BANC[2].description, "1 régime de vol, 2 modes de panne");
assert.equal(SOUS_JEUX_BANC[3].description, "6 régimes de vol, 2 modes de panne");
assert.equal(CLE_MODELE_RETENU, "lstm");
assert.equal(SEUIL_BANC, 30);

// ---- tirage avec un générateur injecté ----
const numeros = [5, 12, 40, 77];
assert.equal(tirerDansListe(numeros, () => 0), 5);
assert.equal(tirerDansListe(numeros, () => 0.26), 12);
assert.equal(tirerDansListe(numeros, () => 0.5), 40);
assert.equal(tirerDansListe(numeros, () => 0.999), 77);
assert.equal(tirerDansListe(numeros, () => 1), 77, "un générateur qui renvoie 1 ne sort pas de la liste");
assert.equal(tirerDansListe([], () => 0.5), null);
assert.equal(tirerDansListe([9], () => 0.7), 9);

// ---- écart signé : prédite moins vraie ----
assert.equal(calculerEcart(100, 90), 10);
assert.equal(calculerEcart(80, 90), -10);
assert.equal(calculerEcart(50, 50), 0);

// ---- moyenne des erreurs absolues ----
assert.equal(moyenneErreursAbsolues([]), null);
assert.equal(moyenneErreursAbsolues([4]), 4);
assert.equal(moyenneErreursAbsolues([10, -10]), 10, "le signe ne compense pas : on moyenne les valeurs absolues");
assert.equal(moyenneErreursAbsolues([2, -4, 6, -8]), 5);

// ---- familles de modèles ----
assert.equal(familleDeLaCle("lstm"), "deep");
assert.equal(familleDeLaCle("cnn1d"), "deep");
assert.equal(familleDeLaCle("xgboost_phase3"), "machine");
assert.equal(familleDeLaCle("random_forest"), "machine");
assert.equal(familleDeLaCle("reference_naive"), "reference");

// ---- regroupement : Deep learning, Machine learning, puis Référence sans apprentissage ; modèle retenu en premier ----
const modeles = {
  cnn1d: { nom: "CNN 1D", rul: 80 },
  xgboost_phase3: { nom: "XGBoost", rul: 90 },
  lstm: { nom: "Ensemble de 5 LSTM", rul: 85 },
  lightgbm: { nom: "LightGBM", rul: 88 },
  reference_naive: { nom: "Référence naïve", rul: 100 },
};
const groupes = regrouperModeles(modeles);
assert.equal(groupes.length, 3);
assert.equal(groupes[0].titre, "Deep learning");
assert.deepEqual(groupes[0].cles, ["lstm", "cnn1d"]);
assert.equal(groupes[1].titre, "Machine learning");
assert.deepEqual(groupes[1].cles, ["xgboost_phase3", "lightgbm"]);
assert.equal(groupes[2].titre, "Référence sans apprentissage");
assert.deepEqual(groupes[2].cles, ["reference_naive"]);
// sans réseau de neurones : le groupe Deep learning existe, vide
const sansReseaux = regrouperModeles({ xgboost_phase3: { nom: "XGBoost", rul: 90 } });
assert.equal(sansReseaux.length, 3);
assert.deepEqual(sansReseaux[0].cles, []);
assert.deepEqual(sansReseaux[1].cles, ["xgboost_phase3"]);
assert.deepEqual(regrouperModeles({})[1].cles, []);

// ---- RMSE de test archivé du modèle retenu ----
const donnees = {
  origine_connue: {
    FD001: [{ cle: "xgboost_phase3", nom: "XGBoost", rmse_test: 18.5 }, { cle: "lstm", nom: "Ensemble de 5 LSTM", rmse_test: 13.2 }],
    FD002: [{ cle: "lstm", nom: "Ensemble de 5 LSTM", rmse_test: null }],
    FD003: [{ cle: "cnn1d", nom: "CNN 1D", rmse_test: 12 }],
  },
};
assert.deepEqual(rmseArchiveDuModeleRetenu(donnees, "FD001"), { rmse: 13.2, nom: "Ensemble de 5 LSTM" });
assert.equal(rmseArchiveDuModeleRetenu(donnees, "FD002"), null, "rmse null : non disponible");
assert.equal(rmseArchiveDuModeleRetenu(donnees, "FD003"), null, "modèle retenu absent");
assert.equal(rmseArchiveDuModeleRetenu(donnees, "FD004"), null, "sous-jeu absent");
assert.equal(rmseArchiveDuModeleRetenu(null, "FD001"), null, "réponse absente");
assert.equal(rmseArchiveDuModeleRetenu({}, "FD001"), null);

// ---- plafond d'entraînement ----
assert.equal(depasseLePlafond(126, 125), true);
assert.equal(depasseLePlafond(125, 125), false);
assert.equal(depasseLePlafond(40, 125), false);

console.log("ok");
