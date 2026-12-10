// Script de test Node des fonctions pures de api/interface/js/pur.js (lancé par tests/test_interface_js.py).
// Aucun paquet npm : seulement le module « node:assert » fourni avec Node.
import assert from "node:assert/strict";
import { construireDemande, decouperFichier, trierParCycle, empreinteTexte, adresseComplete, validerAdresseApi, choisirCleEnvoyee, calculerCascade, echelleLineaire, sensEcrit, classerAlerte, enAlerte, ALERTE_CORRECTE, ALERTE_MANQUEE, FAUSSE_ALERTE, RIEN_A_SIGNALER, construireSuivi, nettoyerTexte, raisonNonEnregistre, analyserAvertissements, familleDuModele, familleDuNom, phraseModelesEnAlerte, ancrageEtiquette, pourcentageRuban, LONGUEUR_REFERENCE_MAX, phrasePlafond, retenuActeSur, RUL_PLAFOND, SOUS_JEUX_RETENU_ACTE } from "./pur.mjs";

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

// ---- construireSuivi : la référence change dès que les valeurs envoyées à un même cycle peuvent changer ----
const testNasa = { source: "test", sousJeu: "FD001", numero: 49, empreinteFichier: "", origineConnue: true, debut: 1 };
assert.deepEqual(construireSuivi(testNasa), { origine: "test_nasa", reference: "FD001-49" });
// un autre moteur, un autre sous-jeu, le mode sans origine et un début décalé donnent chacun une autre référence
const referencesTest = [
  construireSuivi(testNasa).reference,
  construireSuivi(Object.assign({}, testNasa, { numero: 50 })).reference,
  construireSuivi(Object.assign({}, testNasa, { sousJeu: "FD002" })).reference,
  construireSuivi(Object.assign({}, testNasa, { origineConnue: false, debut: 1 })).reference,
  construireSuivi(Object.assign({}, testNasa, { origineConnue: false, debut: 37 })).reference,
  construireSuivi(Object.assign({}, testNasa, { origineConnue: false, debut: 38 })).reference,
];
assert.equal(new Set(referencesTest).size, referencesTest.length, "deux suivis différents ont la même référence");
// le début n'a aucun effet quand le premier vol est connu (mêmes valeurs aux mêmes cycles)
assert.equal(construireSuivi(Object.assign({}, testNasa, { debut: 99 })).reference, "FD001-49");
// un début illisible vaut 1
assert.equal(construireSuivi(Object.assign({}, testNasa, { origineConnue: false, debut: "x" })).reference, "FD001-49-so1");
// fichier : origine « fichier », l'empreinte du contenu distingue deux fichiers de même nom
const fichierA = construireSuivi({ source: "fichier", sousJeu: "FD003", numero: 0, empreinteFichier: "a1b2c3", nomFichier: "moteur.txt", origineConnue: true, debut: 1 });
const fichierB = construireSuivi({ source: "fichier", sousJeu: "FD003", numero: 0, empreinteFichier: "d4e5f6", nomFichier: "moteur.txt", origineConnue: true, debut: 1 });
assert.equal(fichierA.origine, "fichier");
assert.notEqual(fichierA.reference, fichierB.reference);
// le NOM du fichier n'entre jamais dans la référence (GET /historique la montre à tout visiteur) : l'empreinte suffit
const nomConfidentiel = "ACME_moteur_SN4471_client_confidentiel.csv";
const fichierNomme = construireSuivi({ source: "fichier", sousJeu: "FD001", numero: 0, empreinteFichier: "1a2b3c4d", nomFichier: nomConfidentiel, origineConnue: true, debut: 1 });
assert.equal(fichierNomme.reference, "FD001-f1a2b3c4d");
assert.equal(fichierNomme.reference.indexOf("ACME"), -1);
// longueur : jamais plus de 80 points de code, même avec une empreinte démesurée ; jamais de caractère refusé par l'API
const fichierLong = construireSuivi({ source: "fichier", sousJeu: "FD004", numero: 0, empreinteFichier: "f".repeat(200), nomFichier: "x", origineConnue: false, debut: 12 });
assert.ok(Array.from(fichierLong.reference).length >= 1 && Array.from(fichierLong.reference).length <= LONGUEUR_REFERENCE_MAX);
// l'API (verifier_suivi) refuse toute catégorie Unicode C* (contrôle, format, moitié d'emoji, privé, non attribué) et U+2028/U+2029
const refuse = /[\p{C}\u2028\u2029]/u;
assert.equal(refuse.test(fichierLong.reference), false);
assert.equal(refuse.test(fichierNomme.reference), false);
// nettoyerTexte retire tout ce que l'API refuse : U+00AD (trait d'union conditionnel), U+200B à U+200F, U+200D (ZWJ des emoji), U+FEFF, U+E000 (usage privé), U+0378 (non attribué)
assert.equal(nettoyerTexte("a\u0000b\u2029c"), "abc");
assert.equal(nettoyerTexte("mesures\u00ADmoteur"), "mesuresmoteur");
assert.equal(nettoyerTexte("\u200Emesures\u200B.csv\uFEFF"), "mesures.csv");
assert.equal(nettoyerTexte("a\u200Db\uE000c\u0378d"), "abcd");
assert.equal(refuse.test(nettoyerTexte("moteur-\u{1F468}\u200D\u{1F527}.csv\u00AD\u200F\uFEFF")), false);
// un emoji (2 unités UTF-16) à la 80e position n'est jamais coupé en deux : la référence reste du texte bien formé
const longueNom = "x".repeat(72) + "\u{1F600}"; // « FD001-f » (7) + 72 + 1 emoji = exactement 80 points de code
const coupe = construireSuivi({ source: "fichier", sousJeu: "FD001", numero: 0, empreinteFichier: longueNom, origineConnue: true, debut: 1 });
assert.equal(refuse.test(coupe.reference), false);
assert.equal(coupe.reference.endsWith("\u{1F600}"), true, "l'emoji entier tient dans les 80 points de code");
const tropLong = construireSuivi({ source: "fichier", sousJeu: "FD001", numero: 0, empreinteFichier: "x".repeat(72) + "\u{1F600}\u{1F600}", origineConnue: true, debut: 1 });
assert.equal(Array.from(tropLong.reference).length, LONGUEUR_REFERENCE_MAX);
assert.equal(refuse.test(tropLong.reference), false, "aucune moitié d'emoji ne reste en bout de référence");

// ---- phrasePlafond : la part du plafond dans l'écart est CALCULÉE, jamais supposée ----
const fmt = (valeur, decimales) => valeur.toFixed(decimales).replace(".", ",");
assert.equal(RUL_PLAFOND, 125);
assert.equal(phrasePlafond(100, 125, 125, fmt), "", "vraie RUL pas au-delà du plafond : le plafond n'explique rien, pas de phrase");
// vraie 194, prédite 120 : écart 74, le plafond explique au plus 69 (> la moitié) : « pour l'essentiel »
assert.match(phrasePlafond(120, 194, 125, fmt), /Pour l'essentiel, le plafond explique au plus 69,0 cycles de cet écart de 74,0 cycles/);
// vraie 128, prédite 103,6 : écart 24,4, le plafond explique au plus 3 cycles (12 %) : jamais « l'essentiel »
const faible = phrasePlafond(103.6, 128, 125, fmt);
assert.match(faible, /le plafond explique au plus 3,0 cycles de cet écart de 24,4 cycles/);
assert.match(faible, /le reste est une erreur du modèle/);
assert.equal(faible.indexOf("essentiel"), -1);
// prédite au-dessus de la vraie RUL : le plafond ne peut pas l'expliquer
assert.match(phrasePlafond(140, 130, 125, fmt), /le plafond n'explique pas l'écart/);

// ---- modèle retenu : acté sur FD001 et FD002 seulement (décision de l'équipe attendue sur FD003 et FD004) ----
assert.deepEqual(SOUS_JEUX_RETENU_ACTE, ["FD001", "FD002"]);
assert.equal(retenuActeSur("FD001"), true);
assert.equal(retenuActeSur("FD002"), true);
assert.equal(retenuActeSur("FD003"), false);
assert.equal(retenuActeSur("FD004"), false);

// ---- raisonNonEnregistre : dit la vérité sur ce que la base a gardé ----
assert.match(raisonNonEnregistre({ enregistrement: null }), /base/);
const bilanVide = { predictions_deja_presentes_differentes: [], alertes_contradictoires: [] };
assert.match(raisonNonEnregistre({ enregistrement: Object.assign({}, bilanVide, { predictions_deja_presentes_differentes: [{}] }) }), /1 prédiction de ce moteur est déjà en base/);
assert.match(raisonNonEnregistre({ enregistrement: Object.assign({}, bilanVide, { predictions_deja_presentes_differentes: [{}, {}], alertes_contradictoires: [{}] }) }), /2 prédictions de ce moteur sont déjà en base.*1 alerte ne correspond/);
assert.match(raisonNonEnregistre({ enregistrement: bilanVide }), /pas confirmé/);

// ---- analyserAvertissements : un modèle absent devient une ligne du tableau, le reste reste affiché ----
const analyse = analyserAvertissements([
  "Modèle indisponible, absent de cette réponse : CNN 1D (le fichier du modèle est illisible (EOFError)).",
  "Le fichier contient un cycle en trop.",
]);
assert.equal(analyse.indisponibles.length, 1);
assert.equal(analyse.indisponibles[0].nom, "CNN 1D");
assert.equal(analyse.indisponibles[0].raison, "le fichier du modèle est illisible (EOFError)");
assert.deepEqual(analyse.autres, ["Le fichier contient un cycle en trop."]);
assert.equal(analyserAvertissements([]).indisponibles.length, 0);

// ---- familles de modèles : deep learning (réseaux) ou machine learning (arbres, référence naïve) ----
assert.equal(familleDuModele("lstm"), "deep");
assert.equal(familleDuModele("cnn1d"), "deep");
assert.equal(familleDuModele("xgboost_phase3"), "machine");
assert.equal(familleDuModele("reference_naive"), "reference");
assert.equal(familleDuModele("xgboost_sans_origine"), "machine");
assert.equal(familleDuNom("Ensemble de 5 LSTM"), "deep");
assert.equal(familleDuNom("CNN 1D"), "deep");
assert.equal(familleDuNom("Random Forest"), "machine");
assert.equal(familleDuNom("Reference naive (moyenne)"), "reference");
assert.equal(familleDuNom("Référence naïve"), "reference");

// ---- phrase « modèles en alerte » : accord correct ----
assert.equal(phraseModelesEnAlerte(0, 6), "Aucun modèle sur 6 n'est en alerte.");
assert.equal(phraseModelesEnAlerte(1, 6), "1 modèle sur 6 est en alerte.");
assert.equal(phraseModelesEnAlerte(3, 6), "3 modèles sur 6 sont en alerte.");

// ---- ancrage d'une étiquette du ruban : jamais hors du ruban ----
assert.equal(ancrageEtiquette(3, 15), "gauche");
assert.equal(ancrageEtiquette(50, 15), "centre");
assert.equal(ancrageEtiquette(100, 15), "droite");
assert.equal(ancrageEtiquette(85, 15), "droite");

// ---- ruban de potentiel : position en pourcentage, bornée entre 0 et 100 ----
assert.equal(pourcentageRuban(0, 125), 0);
assert.equal(pourcentageRuban(62.5, 125), 50);
assert.equal(pourcentageRuban(125, 125), 100);
assert.equal(pourcentageRuban(140, 125), 100);
assert.equal(pourcentageRuban(-5, 125), 0);
assert.equal(pourcentageRuban(NaN, 125), 0);
assert.equal(pourcentageRuban(30, 125), 24);

console.log("ok");
