// Tests de api/interface/js/pur_onglets.js (copié en pur_onglets.mjs à côté de ce script par test_interface_onglets.py).
import assert from "node:assert";
import { construireMatriceRmse, meilleureCase } from "./pur_onglets.mjs";

// Un /modeles réduit : FD002 n'a pas de chiffre pour xgboost, FD003 n'a pas du tout de CNN.
const donnees = {
  origine_connue: {
    FD001: [
      { cle: "lstm", nom: "Ensemble de 5 LSTM", rmse_test: 14.0 },
      { cle: "xgboost_phase3", nom: "XGBoost", rmse_test: 18.5 },
    ],
    FD002: [
      { cle: "lstm", nom: "Ensemble de 5 LSTM", rmse_test: 20.1 },
      { cle: "xgboost_phase3", nom: "XGBoost", rmse_test: null },
    ],
    FD003: [{ cle: "lstm", nom: "Ensemble de 5 LSTM", rmse_test: 13.2 }],
    FD004: [{ cle: "cnn1d", nom: "CNN 1D", rmse_test: 25.0 }],
  },
};

const groupes = construireMatriceRmse(donnees, "lstm");
assert.strictEqual(groupes.length, 3);
assert.strictEqual(groupes[0].titre, "Deep learning");
assert.strictEqual(groupes[1].titre, "Machine learning");
assert.strictEqual(groupes[2].titre, "Référence sans apprentissage");
assert.deepStrictEqual(groupes[0].lignes.map((l) => l.cle), ["lstm", "cnn1d"]);
assert.deepStrictEqual(groupes[1].lignes.map((l) => l.cle), ["xgboost_phase3"]);
assert.deepStrictEqual(groupes[0].lignes[0].valeurs, [14.0, 20.1, 13.2, null]);
assert.deepStrictEqual(groupes[0].lignes[1].valeurs, [null, null, null, 25.0]);
assert.deepStrictEqual(groupes[1].lignes[0].valeurs, [18.5, null, null, null]);
assert.strictEqual(groupes[0].lignes[0].retenu, true);
assert.strictEqual(groupes[0].lignes[1].retenu, false);

// meilleure case : FD001 -> lstm (groupe 0, ligne 0) ; FD004 -> cnn1d (groupe 0, ligne 1)
assert.deepStrictEqual(meilleureCase(groupes, 0), { groupe: 0, ligne: 0 });
assert.deepStrictEqual(meilleureCase(groupes, 3), { groupe: 0, ligne: 1 });

// réponse absente ou sans mode : trois groupes vides, aucune erreur
assert.deepStrictEqual(construireMatriceRmse(null, "lstm").map((g) => g.lignes.length), [0, 0, 0]);
assert.strictEqual(meilleureCase(construireMatriceRmse({}, "lstm"), 0), null);

console.log("ok");
