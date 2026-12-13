// pur_historique.js : les transformations de données de l'onglet « Historique », en fonctions PURES (aucun accès à la
// page, aucun appel réseau). Elles sont testées avec Node par tests/test_interface_pur_historique.mjs.
//
// Ce fichier n'importe rien : il peut être chargé tel quel par Node comme par le navigateur.

// Nombre maximal de pages lues pour un moteur (garde-fou : 40 pages de 500 cycles couvrent largement un moteur C-MAPSS).
export const PAGES_MAXIMALES = 40;

// Plafond de la RUL à l'entraînement : échelle minimale des graphiques (ce module n'importe rien ; tests/test_interface.py vérifie
// que la valeur est celle de src/contrat_predictions.py).
const PLAFOND_ECHELLE = 125;
// Nombre de cycles demandés par page à GET /historique/{id_moteur} (maximum accepté par l'API).
export const CYCLES_PAR_PAGE = 500;

/**
 * Dit l'origine d'un moteur en clair, pour une personne qui n'a pas lu le code.
 * @param {string} origine Le champ « origine » de l'API : « test_nasa », « fichier » ou « flux_simule ».
 * @returns {string} Le libellé français ; une origine inconnue est rendue telle quelle (jamais un texte inventé).
 */
export function libelleOrigine(origine) {
  if (origine === "test_nasa") {
    return "moteur de test NASA";
  }
  if (origine === "fichier") {
    return "fichier déposé";
  }
  if (origine === "flux_simule") {
    return "flux simulé";
  }
  return String(origine);
}

/**
 * Dit le mode d'un modèle en clair.
 * @param {string} mode Le champ « mode » du modèle : « sans_origine » ou « origine_connue ».
 * @returns {string} « sans origine », « origine connue » ou le texte reçu, les tirets bas remplacés par des espaces.
 */
export function libelleMode(mode) {
  if (mode === "sans_origine") {
    return "sans origine";
  }
  if (mode === "origine_connue") {
    return "origine connue";
  }
  return String(mode).split("_").join(" ");
}

/**
 * Écrit une date ISO 8601 (UTC) en date et heure locales lisibles, par exemple « 10 déc. 2026, 06:49 ».
 * @param {string|null} texte La date reçue de l'API (« 2026-12-10T05:49:46.446+00:00 »).
 * @param {string} [fuseau] Un fuseau horaire IANA (« UTC », « Europe/Paris »). Absent : celui de la machine.
 * @returns {string} La date lisible, ou un tiret si la date est absente ou illisible.
 */
export function formaterDate(texte, fuseau) {
  if (texte === null || texte === undefined || texte === "") {
    return "—";
  }
  const date = new Date(texte);
  if (Number.isNaN(date.getTime())) {
    return "—";
  }
  const options = { day: "numeric", month: "short", year: "numeric", hour: "2-digit", minute: "2-digit" };
  if (fuseau) {
    options.timeZone = fuseau;
  }
  return date.toLocaleString("fr-FR", options);
}

/**
 * Regroupe les prédictions d'un moteur par modèle : une série par modèle, triée par cycle.
 * @param {Array<Object>} predictions Les éléments « predictions » de l'API (cycle, rul_predite, borne_basse, borne_haute, modele).
 * @returns {Array<Object>} Les séries {cle, nom, mode, points: [{x, y, bas, haut}]}, le modèle « lstm » en premier puis l'ordre alphabétique des clés.
 *   Un point garde bas et haut à null si l'API ne donne pas d'intervalle pour cette prédiction.
 */
export function regrouperParModele(predictions) {
  const parCle = {};
  const cles = [];
  for (let i = 0; i < predictions.length; i++) {
    const prediction = predictions[i];
    const cle = prediction.modele.cle;
    if (!parCle[cle]) {
      parCle[cle] = { cle: cle, nom: prediction.modele.nom, mode: prediction.modele.mode, points: [] };
      cles.push(cle);
    }
    parCle[cle].points.push({ x: prediction.cycle, y: prediction.rul_predite, bas: prediction.borne_basse, haut: prediction.borne_haute });
  }
  // ordre stable : le modèle retenu (clé commençant par « lstm ») d'abord, puis les autres par ordre alphabétique
  cles.sort(function (a, b) {
    const aRetenu = a.indexOf("lstm") === 0;
    const bRetenu = b.indexOf("lstm") === 0;
    if (aRetenu && !bRetenu) {
      return -1;
    }
    if (bRetenu && !aRetenu) {
      return 1;
    }
    if (a < b) {
      return -1;
    }
    if (a > b) {
      return 1;
    }
    return 0;
  });
  const series = [];
  for (let i = 0; i < cles.length; i++) {
    const serie = parCle[cles[i]];
    serie.points.sort(function (a, b) {
      return a.x - b.x;
    });
    series.push(serie);
  }
  return series;
}

/**
 * Extrait la bande d'intervalle d'une série : seulement les points qui ont les deux bornes.
 * @param {Object} serie Une série de `regrouperParModele`.
 * @returns {Array<Object>} Les points {x, bas, haut} (bas ramené à 0 s'il est négatif) ; liste vide s'il n'y a aucun intervalle.
 */
export function pointsDeBande(serie) {
  const points = [];
  for (let i = 0; i < serie.points.length; i++) {
    const point = serie.points[i];
    if (point.bas !== null && point.bas !== undefined && point.haut !== null && point.haut !== undefined) {
      points.push({ x: point.x, bas: Math.max(point.bas, 0), haut: point.haut });
    }
  }
  return points;
}

/**
 * Choisit la série dont on montre la bande : la première qui a au moins un intervalle.
 * @param {Array<Object>} series Les séries de `regrouperParModele`.
 * @returns {Object|null} La série choisie, ou null si aucune n'a d'intervalle.
 */
export function serieAvecBande(series) {
  for (let i = 0; i < series.length; i++) {
    if (pointsDeBande(series[i]).length > 0) {
      return series[i];
    }
  }
  return null;
}

/**
 * Calcule les bornes d'un graphique : plus petit et plus grand cycle, et maximum de l'axe des RUL (multiple de 25).
 * @param {Array<Object>} series Les séries de `regrouperParModele`.
 * @param {number} seuil Le seuil d'alerte à garder visible (0 pour ne pas en tenir compte).
 * @returns {Object} {xmin, xmax, ymax}. Sans aucun point : {xmin: 1, xmax: 2, ymax: 125}.
 */
export function bornesGraphique(series, seuil) {
  let xmin = null;
  let xmax = null;
  let maximum = PLAFOND_ECHELLE; // la RUL est plafonnée à 125 à l'entraînement : échelle minimale
  if (seuil > maximum) {
    maximum = seuil;
  }
  for (let s = 0; s < series.length; s++) {
    for (let i = 0; i < series[s].points.length; i++) {
      const point = series[s].points[i];
      if (xmin === null || point.x < xmin) {
        xmin = point.x;
      }
      if (xmax === null || point.x > xmax) {
        xmax = point.x;
      }
      if (point.y > maximum) {
        maximum = point.y;
      }
      if (point.haut !== null && point.haut !== undefined && point.haut > maximum) {
        maximum = point.haut;
      }
    }
  }
  if (xmin === null) {
    return { xmin: 1, xmax: 2, ymax: PLAFOND_ECHELLE };
  }
  return { xmin: xmin, xmax: xmax, ymax: Math.ceil(maximum / 25) * 25 };
}

/**
 * Ajoute une page de GET /historique/{id_moteur} à ce qui est déjà lu (prédictions et alertes mises bout à bout).
 * @param {Object|null} cumul Ce qui est déjà lu : {moteur, nb_lectures, nb_predictions_total, nb_cycles_total, predictions, alertes, statuts, pages}, ou null pour la première page.
 * @param {Object} page La réponse de l'API pour une page.
 * @returns {Object} Le nouveau cumul (l'en-tête et les statuts viennent de la première page).
 */
export function ajouterPage(cumul, page) {
  if (cumul === null) {
    return {
      moteur: page.moteur,
      nb_lectures: page.nb_lectures,
      nb_predictions_total: page.nb_predictions_total,
      nb_cycles_total: page.nb_cycles_total,
      predictions: page.predictions.slice(),
      alertes: page.alertes.slice(),
      statuts: page.statuts,
      pages: 1,
    };
  }
  for (let i = 0; i < page.predictions.length; i++) {
    cumul.predictions.push(page.predictions[i]);
  }
  for (let i = 0; i < page.alertes.length; i++) {
    cumul.alertes.push(page.alertes[i]);
  }
  cumul.pages = cumul.pages + 1;
  return cumul;
}

/**
 * Dit s'il faut lire une page de plus.
 * @param {Object} page La dernière page lue.
 * @param {number} pagesLues Le nombre de pages déjà lues, cette page comprise.
 * @returns {boolean} Vrai si l'API annonce un cycle suivant et que la limite de sécurité n'est pas atteinte.
 */
export function pageSuivanteAttendue(page, pagesLues) {
  if (page.cycle_suivant === null || page.cycle_suivant === undefined) {
    return false;
  }
  return pagesLues < PAGES_MAXIMALES;
}

/**
 * Liste les seuils d'alerte distincts enregistrés pour ce moteur, du plus petit au plus grand. Un moteur peut en avoir plusieurs :
 * le curseur du seuil bouge pendant le rejeu et chaque requête porte le seuil du moment, et le Banc d'essai écrit avec son propre seuil.
 * @param {Array<Object>} alertes Les alertes de l'API.
 * @returns {Array<number>} Les seuils distincts (liste vide s'il n'y a aucune alerte : le seuil n'est alors pas connu, on ne l'invente pas).
 */
export function seuilsEnregistres(alertes) {
  const seuils = [];
  for (let i = 0; i < alertes.length; i++) {
    if (seuils.indexOf(alertes[i].seuil) === -1) {
      seuils.push(alertes[i].seuil);
    }
  }
  seuils.sort(function (a, b) {
    return a - b;
  });
  return seuils;
}

/**
 * Liste les modèles distincts qui ont prédit pour ce moteur, avec leur précision de version (mode, sous-jeu, commit, empreinte).
 * @param {Array<Object>} predictions Les prédictions de l'API.
 * @returns {Array<Object>} Un élément par clé de modèle : {cle, nom, mode, sous_jeu, commit, empreinte_fichier, nb_predictions}, dans l'ordre des séries.
 */
export function resumerModeles(predictions) {
  const parCle = {};
  for (let i = 0; i < predictions.length; i++) {
    const modele = predictions[i].modele;
    if (!parCle[modele.cle]) {
      parCle[modele.cle] = {
        cle: modele.cle,
        nom: modele.nom,
        mode: modele.mode,
        sous_jeu: modele.sous_jeu,
        commit: modele.commit,
        empreinte_fichier: modele.empreinte_fichier,
        nb_predictions: 0,
      };
    }
    parCle[modele.cle].nb_predictions = parCle[modele.cle].nb_predictions + 1;
  }
  const series = regrouperParModele(predictions);
  const resultat = [];
  for (let i = 0; i < series.length; i++) {
    resultat.push(parCle[series[i].cle]);
  }
  return resultat;
}

/**
 * Écrit en français ce qui s'est passé quand un appel de l'historique échoue, et quoi faire.
 * @param {number} statut Le code HTTP de l'erreur (0 si le serveur est injoignable).
 * @param {string} messageApi Le message déjà rédigé par l'API ou par appels.js.
 * @param {string} cible « liste » (liste des moteurs) ou « moteur » (détail d'un moteur).
 * @returns {string} Le message à afficher.
 */
export function messageErreurHistorique(statut, messageApi, cible) {
  if (statut === 0) {
    return "L'API ne répond pas, l'historique n'a pas pu être lu. Vérifiez que le serveur est lancé, puis cliquez sur « Actualiser ».";
  }
  if (statut === 401) {
    return messageApi; // appels.js dit déjà où saisir la clé de consultation
  }
  if (statut === 404 && cible === "moteur") {
    return "Ce moteur n'est pas dans la base du serveur (il n'a pas été enregistré, ou la base de démonstration a été vidée). Revenez à la liste et choisissez un moteur enregistré.";
  }
  if (statut === 422) {
    return "L'API a refusé la demande d'historique : " + messageApi + " Revenez à la liste, puis recommencez.";
  }
  return "L'historique n'a pas pu être lu : " + messageApi + " Cliquez sur « Actualiser » pour réessayer.";
}
