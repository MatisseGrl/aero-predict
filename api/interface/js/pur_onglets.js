// pur_onglets.js : fonctions PURES des onglets Modèles, Explication et Supervision (aucun accès à la page, aucun appel
// réseau). Elles sont testées avec Node, sans serveur (tests/test_interface_pur_onglets.mjs).

// Les quatre sous-jeux, dans l'ordre des colonnes du tableau de vue d'ensemble.
export const SOUS_JEUX_VUE = ["FD001", "FD002", "FD003", "FD004"];

// Clés des modèles de deep learning (les mêmes que CLES_DEEP_LEARNING de pur.js) ; les autres sont du machine learning.
const CLES_DEEP = ["lstm", "cnn1d", "lstm_1_reseau"];
// Clé de la référence sans apprentissage (une simple moyenne), rangée dans un groupe à part.
const CLES_REFERENCE = ["reference_naive"];

/**
 * Construit la matrice « RMSE de test par modèle et par sous-jeu » à partir de la réponse de GET /modeles.
 * Seul le mode « origine_connue » est lu (celui de l'évaluation officielle). Une case sans chiffre vaut null.
 * @param {Object|null} donnees La réponse de /modeles ({origine_connue: {FD001: [{cle, nom, rmse_test}]...}}).
 * @param {string} cleRetenue La clé du modèle retenu (« lstm »).
 * @returns {Array<Object>} Trois groupes {titre, lignes} : « Deep learning », « Machine learning » puis « Référence sans apprentissage » ; une ligne vaut
 *   {cle, nom, retenu, valeurs}, valeurs étant une liste de 4 nombres ou null, dans l'ordre FD001 à FD004.
 */
export function construireMatriceRmse(donnees, cleRetenue) {
  const groupes = [
    { titre: "Deep learning", lignes: [] },
    { titre: "Machine learning", lignes: [] },
    { titre: "Référence sans apprentissage", lignes: [] },
  ];
  if (!donnees || !donnees.origine_connue) {
    return groupes;
  }
  // 1re passe : on repère chaque modèle (clé, nom) et on range son chiffre par sous-jeu
  const ordre = [];
  const parCle = {};
  for (let i = 0; i < SOUS_JEUX_VUE.length; i++) {
    const lignes = donnees.origine_connue[SOUS_JEUX_VUE[i]];
    if (!lignes) {
      continue;
    }
    for (let j = 0; j < lignes.length; j++) {
      const ligne = lignes[j];
      if (!parCle[ligne.cle]) {
        parCle[ligne.cle] = { cle: ligne.cle, nom: ligne.nom, retenu: ligne.cle === cleRetenue, valeurs: [null, null, null, null] };
        ordre.push(ligne.cle);
      }
      if (typeof ligne.rmse_test === "number" && Number.isFinite(ligne.rmse_test)) {
        parCle[ligne.cle].valeurs[i] = ligne.rmse_test;
      }
    }
  }
  // 2e passe : chaque modèle va dans son groupe, dans l'ordre où l'API les a donnés
  for (let k = 0; k < ordre.length; k++) {
    const modele = parCle[ordre[k]];
    if (CLES_DEEP.indexOf(modele.cle) !== -1) {
      groupes[0].lignes.push(modele);
    } else if (CLES_REFERENCE.indexOf(modele.cle) !== -1) {
      groupes[2].lignes.push(modele);
    } else {
      groupes[1].lignes.push(modele);
    }
  }
  return groupes;
}

/**
 * Donne l'indice du meilleur (plus petit) RMSE d'une colonne, parmi tous les groupes.
 * @param {Array<Object>} groupes Le résultat de construireMatriceRmse.
 * @param {number} colonne L'indice du sous-jeu (0 à 3).
 * @returns {Object|null} {groupe, ligne} de la meilleure case, ou null si la colonne est vide.
 */
export function meilleureCase(groupes, colonne) {
  let meilleur = null;
  let valeurMin = Infinity;
  for (let g = 0; g < groupes.length; g++) {
    for (let l = 0; l < groupes[g].lignes.length; l++) {
      const valeur = groupes[g].lignes[l].valeurs[colonne];
      if (valeur !== null && valeur < valeurMin) {
        valeurMin = valeur;
        meilleur = { groupe: g, ligne: l };
      }
    }
  }
  return meilleur;
}
