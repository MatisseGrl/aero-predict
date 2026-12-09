// Script de test Node des fonctions pures de api/interface/js/pur.js (lancé par tests/test_interface_js.py).
// Aucun paquet npm : seulement le module « node:assert » fourni avec Node.
import assert from "node:assert/strict";
import { construireDemande, decouperFichier, trierParCycle, classerAlerte, enAlerte, ALERTE_CORRECTE, ALERTE_MANQUEE, FAUSSE_ALERTE, RIEN_A_SIGNALER } from "./pur.mjs";

// ---- construireDemande : jamais de ligne future dans le préfixe ----
const lignesTest = [[1, 1, 0.1], [1, 2, 0.2], [1, 3, 0.3], [1, 4, 0.4], [1, 5, 0.5]];
for (let n = 1; n <= lignesTest.length; n++) {
  const demande = construireDemande({ source: "test", lignes: lignesTest, entete: "", n: n, sousJeu: "FD001", origineConnue: true, seuil: 30 });
  assert.equal(demande.mesures.length, n);
  assert.deepEqual(demande.mesures, lignesTest.slice(0, n));
  const cyclesEnvoyes = demande.mesures.map((ligne) => ligne[1]);
  assert.ok(Math.max(...cyclesEnvoyes) <= n, "un cycle futur est parti");
  assert.equal(demande.sous_jeu, "FD001");
  assert.equal(demande.origine_connue, true);
  assert.equal(demande.seuil_alerte, 30);
  assert.equal(demande.texte, undefined);
}

// ---- fichier : en-tête CSV gardé, lignes futures absentes ----
const csv = "unit_number,time_cycles,op1\n1,1,0.1\n1,2,0.2\n1,3,0.3\n";
const decoupeCsv = decouperFichier(csv);
assert.equal(decoupeCsv.entete, "unit_number,time_cycles,op1");
assert.deepEqual(decoupeCsv.numeros, [1, 2, 3]);
assert.equal(decoupeCsv.etaitTrie, true);
const demandeCsv = construireDemande({ source: "fichier", lignes: decoupeCsv.lignes, entete: decoupeCsv.entete, n: 2, sousJeu: "FD001", origineConnue: false, seuil: 30 });
assert.equal(demandeCsv.texte, "unit_number,time_cycles,op1\n1,1,0.1\n1,2,0.2");
assert.ok(!demandeCsv.texte.includes("1,3,0.3"), "la ligne du cycle 3 ne doit pas partir au pas 2");
assert.equal(demandeCsv.mesures, undefined);

// ---- fichier C-MAPSS sans en-tête (espaces) : pas d'en-tête ajouté ----
const brut = "1 1 0.1\n1 2 0.2\n\n1 3 0.3\n";
const decoupeBrut = decouperFichier(brut);
assert.equal(decoupeBrut.entete, "");
assert.equal(decoupeBrut.lignes.length, 3);
const demandeBrut = construireDemande({ source: "fichier", lignes: decoupeBrut.lignes, entete: "", n: 1, sousJeu: "FD003", origineConnue: false, seuil: 10 });
assert.equal(demandeBrut.texte, "1 1 0.1");

// ---- fichier à l'envers : trié, donc le premier préfixe est le cycle 1 (jamais le cycle 3 d'abord) ----
const aLEnvers = "1 3 0.3\n1 1 0.1\n1 2 0.2\n";
const decoupeEnvers = decouperFichier(aLEnvers);
assert.deepEqual(decoupeEnvers.numeros, [1, 2, 3]);
assert.equal(decoupeEnvers.etaitTrie, false);
const premierPas = construireDemande({ source: "fichier", lignes: decoupeEnvers.lignes, entete: "", n: 1, sousJeu: "FD001", origineConnue: false, seuil: 30 });
assert.equal(premierPas.texte, "1 1 0.1");

// ---- tri stable : à égalité de cycle, l'ordre d'origine est gardé ----
const triStable = trierParCycle(["a", "b", "c"], [2, 1, 1]);
assert.deepEqual(triStable.lignes, ["b", "c", "a"]);

// ---- les quatre statuts d'alerte, et le cas pile au seuil ----
assert.equal(classerAlerte(true, 10, 30), ALERTE_CORRECTE);
assert.equal(classerAlerte(false, 10, 30), ALERTE_MANQUEE);
assert.equal(classerAlerte(true, 80, 30), FAUSSE_ALERTE);
assert.equal(classerAlerte(false, 80, 30), RIEN_A_SIGNALER);
assert.equal(ALERTE_MANQUEE, "ALERTE MANQUÉE");
// pile au seuil : la vraie RUL égale au seuil est « proche de la panne » (<=), la RUL prédite égale au seuil déclenche l'alerte
assert.equal(classerAlerte(true, 30, 30), ALERTE_CORRECTE);
assert.equal(classerAlerte(false, 30, 30), ALERTE_MANQUEE);
assert.equal(classerAlerte(true, 30.01, 30), FAUSSE_ALERTE);
assert.equal(enAlerte(30, 30), true);
assert.equal(enAlerte(30.01, 30), false);

console.log("ok");
