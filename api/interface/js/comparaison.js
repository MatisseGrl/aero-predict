// comparaison.js : l'onglet « Comparer les modèles ». Il lit GET /modeles (chiffres de test PRÉENREGISTRÉS dans des
// fichiers versionnés) et les montre : tableau, barres du RMSE, et, en mode sans origine, l'effet d'un suivi qui
// commence tard (tableau rmse_test_par_k). Aucun calcul en direct ici.

import { creer, ajouter, vider, fr, creerTableau } from "./outils.js";
import { lireModeles, ErreurApi } from "./appels.js";
import { tracerBarres } from "./graphiques.js";
import { afficherStatuts, STATUT_PREENREGISTRE, STATUT_REEL } from "./statuts.js";

const SOUS_JEUX = ["FD001", "FD002", "FD003", "FD004"];
const CLE_MODELE_RETENU = "lstm";

// Les deux modes de l'API, avec le titre et l'explication affichés.
const MODES = [
  {
    cle: "origine_connue",
    titre: "Premier vol connu : suivi depuis le cycle 1",
    explication: "Modèles de l'évaluation : ils lisent l'âge du moteur. Chiffres mesurés sur le jeu de test officiel, un moteur égale un point.",
  },
  {
    cle: "sans_origine",
    titre: "Sans origine : suivi qui peut commencer à n'importe quel âge",
    explication: "Modèles qui ne lisent que les derniers cycles. Chiffres à K = 0 (suivi depuis le cycle 1), puis effet d'un suivi qui commence K cycles plus tard.",
  },
];

const el = {};
let donnees = null; // la réponse de /modeles, lue une seule fois

/**
 * Trie les lignes de modèles par RMSE croissant (le meilleur d'abord) ; les modèles sans chiffre vont à la fin.
 * @param {Array<Object>} lignes Les lignes de /modeles pour un mode et un sous-jeu.
 * @returns {Array<Object>} Une copie triée.
 */
function trierParRmse(lignes) {
  const copie = lignes.slice();
  copie.sort(function (a, b) {
    if (a.rmse_test === null && b.rmse_test === null) {
      return 0;
    }
    if (a.rmse_test === null) {
      return 1;
    }
    if (b.rmse_test === null) {
      return -1;
    }
    return a.rmse_test - b.rmse_test;
  });
  return copie;
}

/**
 * Écrit le nom d'un modèle, avec la mention « modèle retenu » pour l'ensemble de 5 LSTM.
 * @param {Object} ligne Une ligne de /modeles : {cle, nom...}.
 * @returns {string} Le nom à afficher.
 */
function nomAffiche(ligne) {
  if (ligne.cle === CLE_MODELE_RETENU) {
    return ligne.nom + " (modèle retenu)";
  }
  return ligne.nom;
}

/**
 * Fabrique le tableau d'effet d'un suivi qui commence K cycles plus tard (modèles sans origine).
 * Pour K > 0 seuls les moteurs assez longs restent (n) : on compare donc le RMSE à K avec le RMSE à K = 0 sur les MÊMES moteurs.
 * @param {Array<Object>} lignes Les lignes de /modeles du mode sans origine.
 * @returns {HTMLElement|null} Le tableau, ou null s'il n'y a aucun chiffre par K.
 */
function creerTableauParK(lignes) {
  const rangees = [];
  for (let i = 0; i < lignes.length; i++) {
    const parK = lignes[i].rmse_test_par_k;
    if (!parK) {
      continue;
    }
    const valeursK = Object.keys(parK);
    valeursK.sort(function (a, b) {
      return Number(a) - Number(b);
    });
    for (let j = 0; j < valeursK.length; j++) {
      const un = parK[valeursK[j]];
      rangees.push([lignes[i].nom + ", K = " + valeursK[j], String(un.n), fr(un.rmse, 2), fr(un.rmse_k0_memes_moteurs, 2)]);
    }
  }
  if (rangees.length === 0) {
    return null;
  }
  return creerTableau(
    "RMSE de test selon K, le nombre de cycles retirés au début du suivi",
    ["Modèle et K", "Moteurs (n)", "RMSE à K", "RMSE à K = 0, mêmes moteurs"],
    rangees
  );
}

/**
 * Fabrique la section d'un mode : titre, explication, tableau des chiffres, barres du RMSE, source et tableau par K.
 * @param {Object} mode Un élément de MODES.
 * @param {string} sousJeu Le sous-jeu choisi.
 * @returns {HTMLElement} La section.
 */
function creerSection(mode, sousJeu) {
  const section = creer("section", "section-comparaison");
  section.appendChild(creer("h2", "", mode.titre));
  section.appendChild(creer("p", "note", mode.explication));
  const lignes = donnees[mode.cle][sousJeu];
  if (!lignes || lignes.length === 0) {
    section.appendChild(creer("p", "vide", "Aucun modèle disponible pour ce sous-jeu dans ce mode."));
    return section;
  }
  const triees = trierParRmse(lignes);

  const rangees = [];
  const rangeesBarres = [];
  const barres = [];
  for (let i = 0; i < triees.length; i++) {
    rangeesBarres.push([nomAffiche(triees[i]), fr(triees[i].rmse_test, 2)]);
    rangees.push([nomAffiche(triees[i]), fr(triees[i].rmse_test, 2), fr(triees[i].score_nasa_test, 1)]);
    barres.push({ nom: nomAffiche(triees[i]), valeur: triees[i].rmse_test, miseEnAvant: triees[i].cle === CLE_MODELE_RETENU });
  }
  section.appendChild(creerTableau(
    "Chiffres de test de " + sousJeu + " (plus petit égale mieux)",
    ["Modèle", "RMSE de test (cycles)", "Score NASA de test"],
    rangees
  ));
  let largeur = el.contenu.clientWidth;
  if (!largeur) {
    largeur = 640;
  }
  section.appendChild(tracerBarres({
    titre: "RMSE de test par modèle, " + sousJeu + ", " + mode.titre,
    description: "Barres horizontales : plus la barre est courte, plus l'erreur de test est petite. Les mêmes valeurs sont dans le tableau.",
    largeur: Math.min(largeur, 760),
    barres: barres,
    unite: "RMSE de test, en cycles (plus petit égale mieux)",
    tableau: { legende: "RMSE de test par modèle", entetes: ["Modèle", "RMSE de test (cycles)"], lignes: rangeesBarres },
  }));
  if (donnees.sources && donnees.sources[mode.cle]) {
    section.appendChild(creer("p", "note", "Source : " + donnees.sources[mode.cle]));
  }
  if (mode.cle === "sans_origine") {
    const tableauK = creerTableauParK(lignes);
    if (tableauK) {
      section.appendChild(creer("h3", "", "Et si le suivi commence plus tard ?"));
      section.appendChild(creer("p", "avertissement-simple", "À lire avec précaution : pour K > 0 seuls les moteurs assez longs restent (colonne n). Comparez le RMSE à K avec la colonne « RMSE à K = 0, mêmes moteurs », pas avec le RMSE de tous les moteurs."));
      section.appendChild(tableauK);
    }
  }
  return section;
}

/**
 * Redessine l'onglet pour le sous-jeu choisi.
 * @returns {void}
 */
function afficher() {
  vider(el.contenu);
  if (!donnees) {
    return;
  }
  for (let i = 0; i < MODES.length; i++) {
    el.contenu.appendChild(creerSection(MODES[i], el.sousJeu.value));
  }
  afficherStatuts(el.statuts, [
    { noms: "chiffres de test (RMSE, score NASA)", statut: STATUT_PREENREGISTRE, source: "relus dans des fichiers versionnés produits avant la démonstration (docs/resultats/) ; rien n'est recalculé sur cet onglet" },
    { noms: "liste des modèles disponibles", statut: STATUT_REEL, source: "l'API vérifie la présence des fichiers de modèles à chaque appel" },
  ]);
}

/**
 * Lit /modeles (une seule fois) puis dessine l'onglet. Appelée à la première ouverture de l'onglet.
 * @returns {Promise<void>}
 */
export async function ouvrirComparaison() {
  if (donnees) {
    afficher();
    return;
  }
  el.chargement.textContent = "Lecture des chiffres de test…";
  el.erreur.textContent = "";
  try {
    donnees = await lireModeles();
    el.chargement.textContent = "";
    afficher();
  } catch (erreur) {
    el.chargement.textContent = "";
    let message = "Une erreur inattendue s'est produite dans la page.";
    if (erreur instanceof ErreurApi) {
      message = erreur.message;
    }
    el.erreur.textContent = message;
  }
}

/**
 * Branche l'onglet : menu du sous-jeu et redessin au changement de taille de la fenêtre.
 * @returns {void}
 */
export function demarrerComparaison() {
  el.sousJeu = document.getElementById("comp-sous-jeu");
  el.contenu = document.getElementById("comp-contenu");
  el.statuts = document.getElementById("statuts-comparaison");
  el.chargement = document.getElementById("comp-chargement");
  el.erreur = document.getElementById("comp-erreur");
  for (let i = 0; i < SOUS_JEUX.length; i++) {
    const option = creer("option", "", SOUS_JEUX[i]);
    option.value = SOUS_JEUX[i];
    el.sousJeu.appendChild(option);
  }
  el.sousJeu.addEventListener("change", afficher);
  let minuterie = null;
  window.addEventListener("resize", function () {
    clearTimeout(minuterie);
    minuterie = setTimeout(afficher, 150);
  });
}
