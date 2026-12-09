// Script de test Node des fonctions pures de api/interface/js/pur.js (lancé par tests/test_interface_js.py).
// Aucun paquet npm : seulement le module « node:assert » fourni avec Node.
import assert from "node:assert/strict";
import { construireDemande, decouperFichier, trierParCycle, empreinteTexte, adresseComplete, validerAdresseApi, choisirCleEnvoyee, calculerCascade, echelleLineaire, sensEcrit, classerAlerte, enAlerte, ALERTE_CORRECTE, ALERTE_MANQUEE, FAUSSE_ALERTE, RIEN_A_SIGNALER } from "./pur.mjs";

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

// ---- cascade d'explication : départ, barres chaînées, arrivée ----
const cascade = calculerCascade({
  reference: 100,
  contributions: [{ capteur: "sensor_11", libelle: "a", contribution: -30 }, { capteur: "sensor_4", libelle: "b", contribution: -12 }, { capteur: "time_cycles", libelle: "c", contribution: 5 }],
  autres: 2,
  prediction: 65,
});
assert.equal(cascade.lignes.length, 6); // référence + 3 capteurs + autres + prédiction
assert.equal(cascade.lignes[0].type, "reference");
assert.equal(cascade.lignes[0].fin, 100);
assert.equal(cascade.lignes[1].debut, 100);
assert.equal(cascade.lignes[1].fin, 70);
assert.equal(cascade.lignes[2].debut, 70); // chaque barre commence où la précédente finit
assert.equal(cascade.lignes[2].fin, 58);
assert.equal(cascade.lignes[3].fin, 63);
assert.equal(cascade.lignes[4].type, "autres");
assert.equal(cascade.lignes[4].fin, 65);
assert.equal(cascade.lignes[5].type, "prediction");
assert.equal(cascade.lignes[5].fin, 65);
assert.equal(cascade.cumulFinal, 65);
assert.equal(cascade.ecart, 0); // référence + somme = prédiction : la cascade retombe exactement
assert.equal(cascade.minimum, 0);
assert.equal(cascade.maximum, 100);
assert.equal(cascade.lignes[1].sens, "raccourcit");
assert.equal(cascade.lignes[3].sens, "allonge");
assert.equal(sensEcrit(0), "sans effet");
// l'axe ne part pas de zéro : il entoure le chemin parcouru (58 à 100) avec une marge
assert.ok(cascade.axeMin > 40 && cascade.axeMin < 58);
assert.ok(cascade.axeMax > 100 && cascade.axeMax < 110);
assert.equal(cascade.axeCoupe, true); // l'axe ne part pas de 0 : les barres d'extrémité sont coupées
// axe qui inclut zéro : pas de coupure à signaler (cas d'une fin de vie, prédiction proche de 0)
const finDeVie = calculerCascade({ reference: 124.8, contributions: [{ capteur: "a", libelle: "a", contribution: -124 }], autres: 0, prediction: 0.8 });
assert.equal(finDeVie.axeCoupe, false);
assert.ok(finDeVie.axeMin <= 0);
// un écart de contrôle non nul est restitué (ici +1 cycle)
assert.equal(calculerCascade({ reference: 10, contributions: [], autres: 0, prediction: 9 }).ecart, 1);
// contributions négatives qui descendent sous zéro : le minimum le suit
assert.equal(calculerCascade({ reference: 10, contributions: [{ capteur: "x", libelle: "x", contribution: -15 }], autres: 0, prediction: -5 }).minimum, -5);
// échelle linéaire
assert.equal(echelleLineaire(50, 0, 100, 0, 200), 100);
assert.equal(echelleLineaire(0, -50, 50, 10, 110), 60);
assert.equal(echelleLineaire(5, 5, 5, 7, 9), 7);

// ---- empreinte de contenu : deux fichiers de même taille mais de contenu différent ----
assert.equal(empreinteTexte("1 1 0.1\n1 2 0.2"), empreinteTexte("1 1 0.1\n1 2 0.2"));
assert.notEqual(empreinteTexte("1 1 0.1\n1 2 0.2"), empreinteTexte("1 1 0.1\n1 2 0.3"));
assert.notEqual(empreinteTexte("ab"), empreinteTexte("ba"));

// ---- adresse de l'API : base vide (même serveur), avec et sans barre finale ----
assert.equal(adresseComplete("", "/sante"), "/sante");
assert.equal(adresseComplete(undefined, "/sante"), "/sante");
assert.equal(adresseComplete("https://api.exemple.io", "/predire"), "https://api.exemple.io/predire");
assert.equal(adresseComplete("https://api.exemple.io/", "/predire"), "https://api.exemple.io/predire");
assert.equal(adresseComplete("https://api.exemple.io///", "/moteurs-test/FD001"), "https://api.exemple.io/moteurs-test/FD001");

// ---- validation de l'adresse de l'API (config.json) ----
assert.deepEqual(validerAdresseApi(""), { valide: true, base: "", raison: "" });
assert.equal(validerAdresseApi("https://api.exemple.io").base, "https://api.exemple.io");
assert.equal(validerAdresseApi("https://api.exemple.io/").base, "https://api.exemple.io");
assert.equal(validerAdresseApi("https://api.exemple.io:8443").base, "https://api.exemple.io:8443");
// exception locale : http seulement pour 127.0.0.1 et localhost
assert.equal(validerAdresseApi("http://127.0.0.1:8000").valide, true);
assert.equal(validerAdresseApi("http://localhost").valide, true);
const refusees = [
  "http://api.exemple.io", "ftp://api.exemple.io", "javascript:alert(1)", "//autre.io", "api.exemple.io", "not a url",
  "https://user:mdp@api.exemple.io", "https://api.exemple.io/v1", "https://api.exemple.io/?a=1", "https://api.exemple.io?a=1",
  "https://api.exemple.io#x", " https://api.exemple.io", "https://api.exemple.io\n", "https://api.exemple.io\t", "https://api.exemple.io\u0001",
  "https://api exemple.io", "https://api.exemple.io:99999", "http://127.0.0.1.autre.io", "http://localhost.autre.io", null, undefined, 42, {},
];
for (const refusee of refusees) {
  assert.equal(validerAdresseApi(refusee).valide, false, "devrait être refusée : " + String(refusee));
  assert.equal(validerAdresseApi(refusee).base, "");
}

// ---- quelle clé part où ----
const base = { adresseValide: true, cleSupervision: "SUP", cleConsultation: "CONS", consultationActive: true };
const avec = (chemin, surcharge) => choisirCleEnvoyee(Object.assign({}, base, { chemin: chemin }, surcharge));
// supervision : la clé de supervision, et elle seule
assert.equal(avec("/supervision/journal?n=50"), "SUP");
assert.equal(avec("/supervision/alertes?n=20"), "SUP");
// lecture et prédiction : la clé de consultation, jamais celle de supervision
for (const chemin of ["/predire", "/predire/fichier", "/modeles", "/expliquer", "/moteurs-test/FD001", "/moteurs-test/FD001/3", "/explicabilite/importance/FD001"]) {
  assert.equal(avec(chemin), "CONS", chemin);
}
// jamais à /sante
assert.equal(avec("/sante"), "");
// consultation ouverte (/sante l'a dit) : aucune clé de consultation envoyée ; inconnue (null) : celle qui est saisie
assert.equal(avec("/predire", { consultationActive: false }), "");
assert.equal(avec("/predire", { consultationActive: null }), "CONS");
// pas de clé saisie : rien
assert.equal(avec("/predire", { cleConsultation: "" }), "");
assert.equal(avec("/supervision/journal", { cleSupervision: "" }), "");
// adresse invalide : jamais de clé, nulle part
for (const chemin of ["/supervision/journal", "/predire", "/sante"]) {
  assert.equal(avec(chemin, { adresseValide: false }), "", chemin);
}

console.log("ok");
