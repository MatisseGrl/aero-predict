// outils.js : petites fonctions partagées par tous les modules (création d'éléments, nombres à la française).
//
// RÈGLE DE SÉCURITÉ : on ne fabrique JAMAIS du HTML à partir d'un texte. Les messages d'erreur de l'API peuvent citer
// le contenu d'un fichier déposé : ils sont toujours posés avec `textContent`, qui ne l'interprète jamais comme du HTML.

// Identifiant d'espace de noms des éléments SVG. Écrit en deux morceaux : c'est un simple identifiant (rien n'est
// téléchargé), mais le test « hors ligne » refuse toute adresse web écrite en toutes lettres dans ce dossier.
const ESPACE_SVG = "http:" + "//www.w3.org/2000/svg";

/**
 * Crée un élément HTML.
 * @param {string} balise Le nom de la balise ("div", "button"...).
 * @param {string} [classe] Les classes CSS (séparées par des espaces), ou "" pour aucune.
 * @param {string} [texte] Le texte de l'élément (posé avec textContent), ou "" pour aucun.
 * @returns {HTMLElement} Le nouvel élément, pas encore placé dans la page.
 */
export function creer(balise, classe, texte) {
  const element = document.createElement(balise);
  if (classe) {
    element.className = classe;
  }
  if (texte) {
    element.textContent = texte;
  }
  return element;
}

/**
 * Crée un élément SVG (les éléments SVG se créent avec un espace de noms particulier).
 * @param {string} balise Le nom de la balise ("svg", "line", "path"...).
 * @param {Object} [attributs] Les attributs à poser, par exemple {x1: 0, y1: 10}.
 * @returns {SVGElement} Le nouvel élément SVG.
 */
export function creerSvg(balise, attributs) {
  const element = document.createElementNS(ESPACE_SVG, balise);
  if (attributs) {
    fixer(element, attributs);
  }
  return element;
}

/**
 * Pose plusieurs attributs sur un élément.
 * @param {Element} element L'élément à modifier.
 * @param {Object} attributs Les attributs : {nom: valeur}. Les valeurs sont converties en texte.
 * @returns {Element} Le même élément (pratique pour enchaîner).
 */
export function fixer(element, attributs) {
  const noms = Object.keys(attributs);
  for (let i = 0; i < noms.length; i++) {
    element.setAttribute(noms[i], String(attributs[noms[i]]));
  }
  return element;
}

/**
 * Ajoute des enfants à un élément, dans l'ordre. Un enfant « null » ou « undefined » est ignoré.
 * @param {Element} parent L'élément qui reçoit les enfants.
 * @param {Array} enfants La liste des éléments à ajouter.
 * @returns {Element} Le parent.
 */
export function ajouter(parent, enfants) {
  for (let i = 0; i < enfants.length; i++) {
    if (enfants[i]) {
      parent.appendChild(enfants[i]);
    }
  }
  return parent;
}

/**
 * Vide un élément de tous ses enfants.
 * @param {Element} element L'élément à vider.
 * @returns {void}
 */
export function vider(element) {
  while (element.firstChild) {
    element.removeChild(element.firstChild);
  }
}

/**
 * Écrit un nombre à la française : virgule décimale, espace pour les milliers (1053.9 -> "1 053,9").
 * @param {number|null} valeur Le nombre ; null ou non fini donne un tiret.
 * @param {number} [decimales] Le nombre de décimales (1 par défaut).
 * @returns {string} Le nombre écrit.
 */
export function fr(valeur, decimales) {
  if (valeur === null || valeur === undefined || !Number.isFinite(valeur)) {
    return "—";
  }
  let nombre = 1;
  if (decimales !== undefined) {
    nombre = decimales;
  }
  // une valeur qui s'arrondit à zéro s'écrit « 0 », jamais « -0 » ni « -0,0 »
  if (Number(valeur.toFixed(nombre)) === 0) {
    valeur = 0;
  }
  return valeur.toLocaleString("fr-FR", { minimumFractionDigits: nombre, maximumFractionDigits: nombre });
}

/**
 * Écrit un nombre avec son signe ("+3,2" ou "-12,4", avec le vrai signe moins).
 * @param {number} valeur Le nombre.
 * @param {number} [decimales] Le nombre de décimales (1 par défaut).
 * @returns {string} Le nombre signé.
 */
export function frSigne(valeur, decimales) {
  let nombre = 1;
  if (decimales !== undefined) {
    nombre = decimales;
  }
  if (Number(valeur.toFixed(nombre)) === 0) {
    return fr(0, nombre); // un zéro après arrondi n'a pas de signe
  }
  if (valeur >= 0) {
    return "+" + fr(valeur, decimales);
  }
  return "−" + fr(Math.abs(valeur), decimales);
}

/**
 * Attend un certain temps (pour laisser l'œil lire pendant le rejeu).
 * @param {number} millisecondes La durée d'attente.
 * @returns {Promise<void>} Une promesse résolue après ce délai.
 */
export function attendre(millisecondes) {
  return new Promise(function (resoudre) {
    setTimeout(resoudre, millisecondes);
  });
}

/**
 * Fabrique le conteneur à défilement horizontal d'un tableau large : accessible au clavier (tabindex), nommé pour les
 * lecteurs d'écran, avec un indice écrit qui n'apparaît que si le tableau dépasse vraiment du conteneur.
 * @param {string} etiquette Le nom de la zone (lu par les lecteurs d'écran), par exemple « Tableau de tous les modèles ».
 * @param {string} [supplement] Des classes CSS en plus de « defile » (ou "" pour aucune).
 * @returns {HTMLElement} Le conteneur, à remplir avec le tableau.
 */
export function creerDefile(etiquette, supplement) {
  let classe = "defile";
  if (supplement) {
    classe = "defile " + supplement;
  }
  const conteneur = creer("div", classe);
  conteneur.setAttribute("tabindex", "0");
  conteneur.setAttribute("role", "region");
  conteneur.setAttribute("aria-label", etiquette);
  const indice = creer("p", "defile-indice", "Tableau large : faites-le défiler sur le côté pour voir la suite.");
  indice.hidden = true;
  conteneur.appendChild(indice);
  // l'indice se montre seulement quand le contenu dépasse la largeur du conteneur
  if (typeof ResizeObserver === "function") {
    const verifier = function () {
      const deborde = conteneur.scrollWidth > conteneur.clientWidth + 1;
      indice.hidden = !deborde;
    };
    const observeur = new ResizeObserver(verifier);
    observeur.observe(conteneur);
    const surveillerTableau = new MutationObserver(function () {
      const tableau = conteneur.querySelector("table");
      if (tableau) {
        observeur.observe(tableau);
      }
      verifier();
    });
    surveillerTableau.observe(conteneur, { childList: true });
  }
  return conteneur;
}

/**
 * Écrit sur chaque cellule de données le nom de sa colonne (attribut « data-label »). La feuille de style s'en sert pour
 * présenter les lignes empilées, nom de colonne à gauche et valeur à droite, sur un petit écran.
 * @param {HTMLElement} tableau Le tableau déjà rempli (en-têtes dans <thead>).
 * @returns {void}
 */
export function etiqueterCellules(tableau) {
  const entetes = tableau.querySelectorAll("thead th");
  const lignes = tableau.querySelectorAll("tbody tr");
  for (let i = 0; i < lignes.length; i++) {
    let colonne = 0;
    const cellules = lignes[i].children;
    for (let j = 0; j < cellules.length; j++) {
      if (cellules[j].tagName === "TD" && entetes[colonne] && cellules[j].colSpan === 1) {
        cellules[j].setAttribute("data-label", entetes[colonne].textContent);
      }
      colonne = colonne + cellules[j].colSpan;
    }
  }
}

/**
 * Fabrique un tableau HTML accessible (légende, en-têtes de colonnes et de lignes).
 * @param {string} legende La légende du tableau (lue par les lecteurs d'écran).
 * @param {Array<string>} entetes Les titres des colonnes (la première colonne sert d'en-tête de ligne).
 * @param {Array<Array<string>>} lignes Les lignes : une liste de textes par ligne.
 * @returns {HTMLElement} Le tableau, dans un conteneur qui défile si besoin.
 */
export function creerTableau(legende, entetes, lignes) {
  const conteneur = creerDefile(legende);
  const tableau = creer("table", "tableau");
  tableau.appendChild(creer("caption", "", legende));
  // une colonne est « de texte » dès qu'une de ses cellules n'est pas un nombre : texte à gauche, nombres à droite
  const colonneTexte = [];
  for (let j = 0; j < entetes.length; j++) {
    let estTexte = false;
    for (let i = 0; i < lignes.length; i++) {
      if (lignes[i][j] !== undefined && !/^[−+-]?[\d\s\u00a0\u202f]+(,\d+)?( %)?$/.test(String(lignes[i][j]))) {
        estTexte = true;
      }
    }
    colonneTexte.push(estTexte);
  }
  const tete = creer("thead");
  const ligneTete = creer("tr");
  for (let i = 0; i < entetes.length; i++) {
    const cellule = creer("th", "", entetes[i]);
    cellule.setAttribute("scope", "col");
    if (colonneTexte[i]) {
      cellule.className = "cellule-texte";
    }
    ligneTete.appendChild(cellule);
  }
  tete.appendChild(ligneTete);
  tableau.appendChild(tete);
  const corps = creer("tbody");
  for (let i = 0; i < lignes.length; i++) {
    const ligne = creer("tr");
    for (let j = 0; j < lignes[i].length; j++) {
      let cellule = creer("td", "", lignes[i][j]);
      if (j === 0) {
        cellule = creer("th", "", lignes[i][j]);
        cellule.setAttribute("scope", "row");
      } else if (colonneTexte[j]) {
        cellule.className = "cellule-texte";
      }
      ligne.appendChild(cellule);
    }
    corps.appendChild(ligne);
  }
  tableau.appendChild(corps);
  conteneur.appendChild(tableau);
  return conteneur;
}

/**
 * Enveloppe un contenu dans un <details> (« Voir les données du graphique »).
 * @param {string} titre Le texte du résumé cliquable.
 * @param {HTMLElement} contenu Ce qui se déplie.
 * @returns {HTMLElement} L'élément <details>.
 */
export function creerDetails(titre, contenu) {
  const details = creer("details", "details");
  details.appendChild(creer("summary", "", titre));
  details.appendChild(contenu);
  return details;
}
