// pur_banc.js : les fonctions « pures » de l'onglet « Banc d'essai » (js/banc.js), c'est-à-dire sans accès à la page web
// (pas de document, pas de fetch) : elles prennent des données et renvoient des données, donc Node peut les tester seules
// (tests/test_interface_pur_banc.mjs). Ce module n'importe rien, pour que ce test puisse le charger tel quel.

// Les quatre sous-jeux NASA C-MAPSS et leur description (mêmes mots que l'onglet Diagnostic).
export const SOUS_JEUX_BANC = [
  { nom: "FD001", description: "1 régime de vol, 1 mode de panne" },
  { nom: "FD002", description: "6 régimes de vol, 1 mode de panne" },
  { nom: "FD003", description: "1 régime de vol, 2 modes de panne" },
  { nom: "FD004", description: "6 régimes de vol, 2 modes de panne" },
];

// Clé du modèle retenu (l'ensemble de 5 LSTM), la même que CLE_MODELE_RETENU de pur.js : ce module n'importe rien, donc la
// valeur est écrite ici aussi (tests/test_interface.py vérifie que les deux sont identiques).
export const CLE_MODELE_RETENU = "lstm";

// Seuil d'alerte du banc d'essai, en cycles (le même que la valeur par défaut du Diagnostic).
export const SEUIL_BANC = 30;

// Clés des modèles de deep learning (les mêmes que CLES_DEEP_LEARNING de pur.js) ; tous les autres sont du machine learning.
const CLES_DEEP_LEARNING = ["lstm", "cnn1d", "lstm_1_reseau"];
// Clé de la référence sans apprentissage (une simple moyenne), rangée dans un groupe à part.
const CLES_REFERENCE = ["reference_naive"];

// Les deux familles de modèles, dans l'ordre d'affichage du tableau.
const FAMILLES = [
  { famille: "deep", titre: "Deep learning" },
  { famille: "machine", titre: "Machine learning" },
  { famille: "reference", titre: "Référence sans apprentissage" },
];

/**
 * Tire un élément au hasard dans une liste. Le générateur de hasard est INJECTÉ (un test donne des valeurs connues).
 * @param {Array} liste La liste où tirer (par exemple les numéros des moteurs de test).
 * @param {function(): number} hasard Une fonction qui renvoie un nombre de 0 inclus à 1 exclu (Math.random en production).
 * @returns {*} L'élément tiré, ou null si la liste est vide.
 */
export function tirerDansListe(liste, hasard) {
  if (liste.length === 0) {
    return null;
  }
  let position = Math.floor(hasard() * liste.length);
  // garde-fou : un générateur qui renverrait exactement 1 ne doit pas sortir de la liste
  if (position >= liste.length) {
    position = liste.length - 1;
  }
  if (position < 0) {
    position = 0;
  }
  return liste[position];
}

/**
 * Calcule l'écart signé entre la RUL prédite et la vraie RUL (prédite moins vraie).
 * Négatif : le modèle annonce une panne plus tôt que la réalité. Positif : plus tard.
 * @param {number} predite La RUL prédite, en cycles.
 * @param {number} vraie La vraie RUL, en cycles.
 * @returns {number} L'écart signé, en cycles.
 */
export function calculerEcart(predite, vraie) {
  return predite - vraie;
}

/**
 * Calcule la moyenne des erreurs absolues d'une liste d'écarts signés.
 * @param {Array<number>} ecarts Les écarts signés (un par moteur tiré).
 * @returns {number|null} La moyenne des valeurs absolues, ou null si la liste est vide.
 */
export function moyenneErreursAbsolues(ecarts) {
  if (ecarts.length === 0) {
    return null;
  }
  let somme = 0;
  for (let i = 0; i < ecarts.length; i++) {
    somme = somme + Math.abs(ecarts[i]);
  }
  return somme / ecarts.length;
}

/**
 * Dit à quelle famille appartient un modèle, d'après sa clé.
 * @param {string} cle La clé du modèle (« lstm », « xgboost_phase3 »...).
 * @returns {string} « deep » ou « machine ».
 */
export function familleDeLaCle(cle) {
  if (CLES_DEEP_LEARNING.indexOf(cle) !== -1) {
    return "deep";
  }
  if (CLES_REFERENCE.indexOf(cle) !== -1) {
    return "reference";
  }
  return "machine";
}

/**
 * Regroupe les modèles d'une réponse de /predire en trois groupes : « Deep learning », « Machine learning » puis « Référence sans apprentissage ».
 * Dans un groupe, le modèle retenu vient en premier, les autres gardent l'ordre de la réponse. Un groupe sans modèle
 * est quand même rendu (liste vide) : la page peut alors écrire « aucun modèle disponible ».
 * @param {Object} modeles Le champ « modeles » de la réponse : {cle: {nom, rul, ...}}.
 * @returns {Array<Object>} [{famille, titre, cles: [...]}, ...] : toujours trois éléments.
 */
export function regrouperModeles(modeles) {
  const cles = Object.keys(modeles);
  const groupes = [];
  for (let g = 0; g < FAMILLES.length; g++) {
    const groupe = { famille: FAMILLES[g].famille, titre: FAMILLES[g].titre, cles: [] };
    // le modèle retenu d'abord
    for (let i = 0; i < cles.length; i++) {
      if (cles[i] === CLE_MODELE_RETENU && familleDeLaCle(cles[i]) === groupe.famille) {
        groupe.cles.push(cles[i]);
      }
    }
    // puis les autres, dans l'ordre de la réponse
    for (let i = 0; i < cles.length; i++) {
      if (cles[i] !== CLE_MODELE_RETENU && familleDeLaCle(cles[i]) === groupe.famille) {
        groupe.cles.push(cles[i]);
      }
    }
    groupes.push(groupe);
  }
  return groupes;
}

/**
 * Cherche dans la réponse de GET /modeles le RMSE de test archivé du modèle retenu, pour un sous-jeu (mode origine connue).
 * @param {Object|null} donnees La réponse de /modeles (ou null si elle n'a pas pu être lue).
 * @param {string} sousJeu « FD001 » à « FD004 ».
 * @returns {Object|null} {rmse, nom} ; null si le chiffre n'est pas disponible (réponse absente, modèle absent, rmse null).
 */
export function rmseArchiveDuModeleRetenu(donnees, sousJeu) {
  if (!donnees || !donnees.origine_connue || !donnees.origine_connue[sousJeu]) {
    return null;
  }
  const lignes = donnees.origine_connue[sousJeu];
  for (let i = 0; i < lignes.length; i++) {
    if (lignes[i].cle === CLE_MODELE_RETENU) {
      if (lignes[i].rmse_test === null || lignes[i].rmse_test === undefined) {
        return null;
      }
      return { rmse: lignes[i].rmse_test, nom: lignes[i].nom };
    }
  }
  return null;
}

/**
 * Dit si le moteur tiré était encore loin de la panne au regard du plafond d'entraînement des modèles (125 cycles).
 * Dans ce cas le plafond peut expliquer une part de l'écart, au plus « vraie moins plafond » cycles (voir `phrasePlafond` de pur.js).
 * @param {number} vraie La vraie RUL, en cycles.
 * @param {number} plafond Le plafond d'entraînement (125).
 * @returns {boolean} Vrai si la vraie RUL dépasse le plafond.
 */
export function depasseLePlafond(vraie, plafond) {
  return vraie > plafond;
}
