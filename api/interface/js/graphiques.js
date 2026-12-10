// graphiques.js : tracés SVG faits à la main (aucune bibliothèque). Deux graphiques : des courbes et des barres.
//
// Chaque graphique est une <figure> qui contient : une légende (liste HTML), le dessin SVG avec un titre et une
// description accessibles (role="img"), et un tableau des mêmes données dans un <details> (lecture au clavier,
// lecteurs d'écran). Les dimensions du SVG sont les dimensions réelles en pixels : le texte garde sa taille sur mobile.

import { creer, creerSvg, ajouter, creerTableau, creerDetails, fr, frSigne } from "./outils.js";
import { echelleLineaire, pourcentageRuban, ancrageEtiquette, RUL_PLAFOND } from "./pur.js";

// Marges autour de la zone de tracé des courbes, en pixels.
const MARGE_GAUCHE = 46;
const MARGE_DROITE = 14;
const MARGE_HAUT = 12;
const MARGE_BAS = 44;

/**
 * Pose des propriétés de couleur CSS sur un élément SVG par son attribut « style ». Les couleurs des courbes sont des
 * jetons de style.css (« var(--accent) ») : un attribut de présentation ne les résout pas partout, le style si.
 * @param {Element} element L'élément SVG.
 * @param {Object} proprietes {propriete: valeur}, par exemple {stroke: "var(--accent)"}.
 * @returns {void}
 */
function colorer(element, proprietes) {
  const noms = Object.keys(proprietes);
  for (let i = 0; i < noms.length; i++) {
    element.style.setProperty(noms[i], proprietes[noms[i]]);
  }
}

// Compteur pour donner un identifiant unique à chaque titre et description de SVG (liaison aria-labelledby).
let compteurSvg = 0;

/**
 * Choisit un pas « agréable » (1, 2, 5, 10, 20, 50...) pour graduer un axe.
 * @param {number} etendue La longueur de l'axe, en unités de données.
 * @param {number} nbGraduations Le nombre approximatif de graduations voulues.
 * @returns {number} Le pas entre deux graduations.
 */
function pasAgreable(etendue, nbGraduations) {
  const brut = etendue / Math.max(nbGraduations, 1);
  const puissance = Math.pow(10, Math.floor(Math.log10(brut)));
  const fraction = brut / puissance;
  let facteur = 10;
  if (fraction <= 1) {
    facteur = 1;
  } else if (fraction <= 2) {
    facteur = 2;
  } else if (fraction <= 5) {
    facteur = 5;
  }
  return facteur * puissance;
}

/**
 * Liste les valeurs graduées d'un axe, du premier multiple du pas jusqu'à la fin de l'axe.
 * @param {number} minimum Le début de l'axe.
 * @param {number} maximum La fin de l'axe.
 * @param {number} nbGraduations Le nombre approximatif de graduations voulues.
 * @returns {Array<number>} Les valeurs à graduer.
 */
export function graduations(minimum, maximum, nbGraduations) {
  const pas = pasAgreable(maximum - minimum, nbGraduations);
  const valeurs = [];
  let valeur = Math.ceil(minimum / pas) * pas;
  while (valeur <= maximum + pas * 0.001) {
    valeurs.push(valeur + 0); // « + 0 » transforme un -0 éventuel en 0 (pas de graduation « -0 »)
    valeur = valeur + pas;
  }
  return valeurs;
}

/**
 * Fabrique la légende d'un graphique de courbes : une liste de BOUTONS BASCULE (aria-pressed). Un bouton enfoncé
 * veut dire « courbe affichée » ; un clic (ou Entrée, ou Espace) la masque ou la montre. Utilisable au clavier.
 * @param {Array<Object>} entrees Les entrées {id, nom, couleur, tirets, epaisseur, bande}.
 * @param {Object} masquees Les identifiants masqués : {id: true}.
 * @param {Function} auChangement Appelée avec l'identifiant quand on bascule une entrée.
 * @returns {HTMLElement} La liste <ul>.
 */
export function creerLegendeBascule(entrees, masquees, auChangement) {
  const liste = creer("ul", "legende");
  for (let i = 0; i < entrees.length; i++) {
    const entree = entrees[i];
    const ligne = creer("li", "legende-ligne");
    const bouton = creer("button", "legende-bouton");
    bouton.type = "button";
    bouton.setAttribute("aria-pressed", String(!masquees[entree.id]));
    const echantillon = creerSvg("svg", { width: 34, height: 14, "aria-hidden": "true", focusable: "false" });
    if (entree.bande) {
      const plage = creerSvg("rect", { x: 1, y: 2, width: 32, height: 10, "fill-opacity": 0.22 });
      colorer(plage, { fill: entree.couleur });
      echantillon.appendChild(plage);
    } else {
      const trait = creerSvg("line", { x1: 1, y1: 7, x2: 33, y2: 7, "stroke-width": entree.epaisseur });
      colorer(trait, { stroke: entree.couleur });
      if (entree.tirets) {
        trait.setAttribute("stroke-dasharray", entree.tirets);
      }
      echantillon.appendChild(trait);
    }
    bouton.appendChild(echantillon);
    bouton.appendChild(creer("span", "legende-nom", entree.nom));
    bouton.addEventListener("click", function () {
      auChangement(entree.id);
    });
    ligne.appendChild(bouton);
    liste.appendChild(ligne);
  }
  return liste;
}

/**
 * Dessine un graphique de courbes (RUL selon le cycle) et renvoie le SVG (la légende et le tableau sont faits à part).
 * @param {Object} options
 *   - titre {string}, description {string} : le titre et la description accessibles du dessin ;
 *   - largeur, hauteur {number} : dimensions en pixels ;
 *   - series {Array}  : {id, nom, couleur, tirets, epaisseur, points: [{x, y}], etiquetteFin} ;
 *   - bande {Object|null} : {id, nom, couleur, points: [{x, bas, haut}]} (intervalle du modèle mis en avant) ;
 *   - lignes {Array} : lignes horizontales {nom, y, couleur} (le seuil d'alerte) ;
 *   - masquees {Object} : les identifiants de courbes masquées par la légende ;
 *   - xmin, xmax, ymax {number} : les bornes des axes (y part toujours de 0) ;
 *   - titreX, titreY {string} : les titres des axes.
 * @returns {SVGElement} Le dessin.
 */
export function dessinerCourbes(options) {
  compteurSvg = compteurSvg + 1;
  const identifiant = "graphique-" + compteurSvg;
  const largeur = Math.max(options.largeur, 280);
  const hauteur = options.hauteur;
  const xmin = options.xmin;
  let xmax = options.xmax;
  if (xmax <= xmin) {
    xmax = xmin + 1; // un seul cycle reçu : on évite une échelle de largeur nulle
  }
  const ymax = options.ymax;
  const zoneL = largeur - MARGE_GAUCHE - MARGE_DROITE;
  const zoneH = hauteur - MARGE_HAUT - MARGE_BAS;

  // conversions : valeur de donnée -> position en pixels dans le dessin
  function posX(x) {
    return MARGE_GAUCHE + ((x - xmin) / (xmax - xmin)) * zoneL;
  }
  function posY(y) {
    return MARGE_HAUT + zoneH - (y / ymax) * zoneH;
  }

  const svg = creerSvg("svg", { width: largeur, height: hauteur, viewBox: "0 0 " + largeur + " " + hauteur, role: "img", class: "graphique" });
  svg.setAttribute("aria-labelledby", identifiant + "-titre " + identifiant + "-desc");
  const titre = creerSvg("title", { id: identifiant + "-titre" });
  titre.textContent = options.titre;
  const description = creerSvg("desc", { id: identifiant + "-desc" });
  description.textContent = options.description;
  ajouter(svg, [titre, description]);

  // zone d'alerte : de 0 au seuil, en rouge pâle (la même que la zone hachurée du ruban)
  for (let i = 0; i < options.lignes.length; i++) {
    const seuil = options.lignes[i];
    if (seuil.y > 0) {
      const hautZone = posY(Math.min(seuil.y, ymax));
      const zone = creerSvg("rect", { x: MARGE_GAUCHE, y: hautZone, width: zoneL, height: MARGE_HAUT + zoneH - hautZone });
      colorer(zone, { fill: "var(--alerte-pale)" });
      svg.appendChild(zone);
    }
  }

  // quadrillage et graduations de l'axe des y
  const valeursY = graduations(0, ymax, 5);
  for (let i = 0; i < valeursY.length; i++) {
    const y = posY(valeursY[i]);
    svg.appendChild(creerSvg("line", { x1: MARGE_GAUCHE, y1: y, x2: largeur - MARGE_DROITE, y2: y, class: "quadrillage" }));
    const etiquette = creerSvg("text", { x: MARGE_GAUCHE - 8, y: y + 4, "text-anchor": "end", class: "graduation" });
    etiquette.textContent = fr(valeursY[i], 0);
    svg.appendChild(etiquette);
  }
  // graduations de l'axe des x
  const valeursX = graduations(xmin, xmax, Math.max(Math.floor(zoneL / 80), 2));
  for (let i = 0; i < valeursX.length; i++) {
    if (!Number.isInteger(valeursX[i])) {
      continue; // l'axe compte des cycles entiers : un pas de 0,2 sur une plage de 2 cycles répéterait le même numéro
    }
    const x = posX(valeursX[i]);
    svg.appendChild(creerSvg("line", { x1: x, y1: MARGE_HAUT + zoneH, x2: x, y2: MARGE_HAUT + zoneH + 5, class: "axe" }));
    const etiquette = creerSvg("text", { x: x, y: MARGE_HAUT + zoneH + 19, "text-anchor": "middle", class: "graduation" });
    etiquette.textContent = fr(valeursX[i], 0);
    svg.appendChild(etiquette);
  }
  svg.appendChild(creerSvg("line", { x1: MARGE_GAUCHE, y1: MARGE_HAUT + zoneH, x2: largeur - MARGE_DROITE, y2: MARGE_HAUT + zoneH, class: "axe" }));
  svg.appendChild(creerSvg("line", { x1: MARGE_GAUCHE, y1: MARGE_HAUT, x2: MARGE_GAUCHE, y2: MARGE_HAUT + zoneH, class: "axe" }));
  const titreAxeX = creerSvg("text", { x: MARGE_GAUCHE + zoneL / 2, y: hauteur - 6, "text-anchor": "middle", class: "titre-axe" });
  titreAxeX.textContent = options.titreX;
  svg.appendChild(titreAxeX);
  const titreAxeY = creerSvg("text", { x: 12, y: MARGE_HAUT + zoneH / 2, "text-anchor": "middle", class: "titre-axe" });
  titreAxeY.setAttribute("transform", "rotate(-90 12 " + (MARGE_HAUT + zoneH / 2) + ")");
  titreAxeY.textContent = options.titreY;
  svg.appendChild(titreAxeY);

  // bande de l'intervalle : un polygone (bord haut aller, bord bas retour)
  if (options.bande && options.bande.points.length > 0 && !options.masquees[options.bande.id]) {
    const points = options.bande.points;
    let chemin = "";
    for (let i = 0; i < points.length; i++) {
      let commande = "L";
      if (i === 0) {
        commande = "M";
      }
      chemin = chemin + commande + posX(points[i].x).toFixed(1) + " " + posY(points[i].haut).toFixed(1) + " ";
    }
    for (let i = points.length - 1; i >= 0; i--) {
      chemin = chemin + "L" + posX(points[i].x).toFixed(1) + " " + posY(points[i].bas).toFixed(1) + " ";
    }
    const bandeIntervalle = creerSvg("path", { d: chemin + "Z", "fill-opacity": 0.2, stroke: "none" });
    colorer(bandeIntervalle, { fill: options.bande.couleur });
    svg.appendChild(bandeIntervalle);
  }

  // lignes horizontales (seuil d'alerte), avec leur nom écrit sur le dessin
  for (let i = 0; i < options.lignes.length; i++) {
    const ligne = options.lignes[i];
    if (ligne.y > ymax) {
      continue;
    }
    const y = posY(ligne.y);
    const traitSeuil = creerSvg("line", { x1: MARGE_GAUCHE, y1: y, x2: largeur - MARGE_DROITE, y2: y, "stroke-width": 2, "stroke-dasharray": "6 4" });
    colorer(traitSeuil, { stroke: ligne.couleur });
    svg.appendChild(traitSeuil);
    // etiquette a gauche : a droite, elle chevaucherait les marqueurs de fin des courbes (dernier cycle recu)
    const etiquette = creerSvg("text", { x: MARGE_GAUCHE + 6, y: y - 5, "text-anchor": "start", class: "etiquette-seuil" });
    etiquette.textContent = ligne.nom;
    svg.appendChild(etiquette);
  }

  // les courbes : couleur, épaisseur ET tirets différents (jamais la couleur seule)
  for (let s = 0; s < options.series.length; s++) {
    const serie = options.series[s];
    if (serie.points.length === 0 || options.masquees[serie.id]) {
      continue;
    }
    let chemin = "";
    for (let i = 0; i < serie.points.length; i++) {
      let commande = "L";
      if (i === 0) {
        commande = "M";
      }
      chemin = chemin + commande + posX(serie.points[i].x).toFixed(1) + " " + posY(serie.points[i].y).toFixed(1) + " ";
    }
    const trait = creerSvg("path", { d: chemin, fill: "none", "stroke-width": serie.epaisseur, "stroke-linejoin": "round", "stroke-linecap": "round" });
    colorer(trait, { stroke: serie.couleur });
    if (serie.tirets) {
      trait.setAttribute("stroke-dasharray", serie.tirets);
    }
    svg.appendChild(trait);
    // moins de 3 points : un trait seul ne se voit pas, on marque chaque point ; sinon un rond au dernier point seulement
    let premierMarque = serie.points.length - 1;
    if (serie.points.length < 3) {
      premierMarque = 0;
    }
    for (let i = premierMarque; i < serie.points.length; i++) {
      const rond = creerSvg("circle", { cx: posX(serie.points[i].x), cy: posY(serie.points[i].y), r: 4.5, "stroke-width": 2.5 });
      colorer(rond, { fill: "var(--surface)", stroke: serie.couleur });
      svg.appendChild(rond);
    }
    // étiquette au bout de la courbe (la vraie RUL se lit sans la couleur) ; bornée en haut pour ne pas sortir du dessin quand la courbe touche le haut de l'échelle
    if (serie.etiquetteFin) {
      const dernier = serie.points[serie.points.length - 1];
      const etiquette = creerSvg("text", { x: Math.min(posX(dernier.x), largeur - MARGE_DROITE - 2), y: Math.max(posY(dernier.y) - 10, MARGE_HAUT + 10), "text-anchor": "end", class: "etiquette-courbe" });
      colorer(etiquette, { fill: serie.couleur });
      etiquette.textContent = serie.etiquetteFin;
      svg.appendChild(etiquette);
    }
  }
  return svg;
}

// Échelle du ruban de potentiel : la RUL est plafonnée à 125 cycles à l'entraînement (une seule copie : pur.js).
const ECHELLE_RUBAN = RUL_PLAFOND;
const PAS_GRADUATION_RUBAN = 25;

/**
 * Fabrique le RUBAN DE POTENTIEL, l'élément signature de l'interface : un ruban horizontal gradué de 0 à 125 cycles
 * (graduation tous les 25), avec la zone d'alerte hachurée jusqu'au seuil, la fourchette de prédiction bornée de deux
 * taquets, le repère plein de la RUL prédite surmonté de sa valeur, et (après révélation) le repère en contour de la
 * vraie RUL. Le ruban est construit une fois ; `mettreAJourRuban` déplace ses éléments (le repère glisse en 250 ms).
 * Il est positionné en pourcentage de sa largeur : il se redimensionne seul. Accessible : role="img" et aria-label complet.
 * @returns {Object} Le ruban : {element, ...éléments internes} ; `element` est à poser dans la page.
 */
export function creerRuban() {
  const racine = creer("div", "ruban");
  racine.setAttribute("role", "img");
  const corps = creer("div", "ruban-corps");
  const haut = creer("div", "ruban-haut");
  const piste = creer("div", "ruban-piste");
  const zone = creer("div", "ruban-zone-alerte");
  const plage = creer("div", "ruban-plage");
  const taquetBas = creer("span", "ruban-taquet");
  const taquetHaut = creer("span", "ruban-taquet");
  ajouter(piste, [zone, plage, taquetBas, taquetHaut]);
  const repere = creer("div", "ruban-repere");
  const valeur = creer("span", "ruban-repere-valeur");
  ajouter(repere, [valeur, creer("span", "ruban-losange"), creer("span", "ruban-aiguille")]);
  ajouter(corps, [haut, piste, repere]);

  // sous la piste : la vraie RUL (cachée tant qu'elle n'est pas révélée), puis les graduations, puis l'étiquette du seuil
  const bas = creer("div", "ruban-bas");
  const vrai = creer("div", "ruban-vrai");
  const vraiValeur = creer("span", "ruban-vrai-valeur");
  ajouter(vrai, [creer("span", "ruban-vrai-losange"), vraiValeur]);
  bas.appendChild(vrai);
  bas.hidden = true;
  const graduationsRuban = creer("div", "ruban-graduations");
  for (let v = 0; v <= ECHELLE_RUBAN; v = v + PAS_GRADUATION_RUBAN) {
    const graduation = creer("span", "ruban-graduation", String(v));
    graduation.style.left = pourcentageRuban(v, ECHELLE_RUBAN) + "%";
    graduationsRuban.appendChild(graduation);
  }
  const rangSeuil = creer("div", "ruban-seuil-rang");
  const etiquetteSeuil = creer("span", "ruban-seuil-etiquette");
  rangSeuil.appendChild(etiquetteSeuil);
  ajouter(racine, [corps, bas, graduationsRuban, rangSeuil]);
  return {
    element: racine, zone: zone, plage: plage, taquetBas: taquetBas, taquetHaut: taquetHaut, repere: repere, valeur: valeur,
    bas: bas, vrai: vrai, vraiValeur: vraiValeur, etiquetteSeuil: etiquetteSeuil,
  };
}

/**
 * Met le ruban à jour (sur place, sans le reconstruire : la transition CSS fait glisser les repères).
 * @param {Object} ruban Le ruban renvoyé par `creerRuban`.
 * @param {Object} o {rul, bas, haut (fourchette, ou null), seuil, alerte (vrai : repère rouge), vraie (RUL vraie, ou null)}, en cycles.
 * @returns {void}
 */
export function mettreAJourRuban(ruban, o) {
  const positionRul = pourcentageRuban(o.rul, ECHELLE_RUBAN);
  const positionSeuil = pourcentageRuban(o.seuil, ECHELLE_RUBAN);
  ruban.zone.style.width = positionSeuil + "%";
  ruban.etiquetteSeuil.textContent = "seuil " + fr(o.seuil, 0);
  ruban.etiquetteSeuil.style.left = positionSeuil + "%";
  // une étiquette proche d'un bord s'écrit vers l'intérieur du ruban (jamais hors de la fiche) ; le repère d'une valeur
  // au-delà de 125 reste collé à l'extrémité (pourcentageRuban borne la position), l'étiquette dit la vraie valeur
  ruban.etiquetteSeuil.setAttribute("data-ancrage", ancrageEtiquette(positionSeuil, 8));
  ruban.repere.setAttribute("data-ancrage", ancrageEtiquette(positionRul, 12));
  ruban.repere.style.left = positionRul + "%";
  ruban.valeur.textContent = fr(o.rul, 1);
  if (Math.round(o.rul * 10) / 10 > ECHELLE_RUBAN) { // comparé à la valeur affichée (une décimale), pas à la valeur brute
    // le repère est collé au bout du ruban : on le dit, sinon la position laisserait croire à la valeur 125
    ruban.valeur.textContent = fr(o.rul, 1) + " (au-delà de " + ECHELLE_RUBAN + ")";
  }
  if (o.alerte) {
    ruban.repere.className = "ruban-repere ruban-repere-alerte";
  } else {
    ruban.repere.className = "ruban-repere";
  }
  let description = "RUL prédite " + fr(o.rul, 1) + " cycles sur un ruban gradué de 0 à " + ECHELLE_RUBAN + " cycles";
  const avecFourchette = o.bas !== null && o.haut !== null;
  ruban.plage.hidden = !avecFourchette;
  ruban.taquetBas.hidden = !avecFourchette;
  ruban.taquetHaut.hidden = !avecFourchette;
  if (avecFourchette) {
    const positionBas = pourcentageRuban(o.bas, ECHELLE_RUBAN);
    const positionHaut = pourcentageRuban(o.haut, ECHELLE_RUBAN);
    ruban.plage.style.left = positionBas + "%";
    ruban.plage.style.width = Math.max(positionHaut - positionBas, 0) + "%";
    ruban.taquetBas.style.left = positionBas + "%";
    ruban.taquetHaut.style.left = positionHaut + "%";
    description = description + ", fourchette de " + fr(Math.max(o.bas, 0), 1) + " à " + fr(o.haut, 1) + " cycles";
  }
  description = description + ". Zone d'alerte hachurée jusqu'au seuil de " + fr(o.seuil, 0) + " cycles. ";
  if (o.alerte) {
    description = description + "La RUL prédite est dans la zone d'alerte.";
  } else {
    description = description + "La RUL prédite est hors de la zone d'alerte.";
  }
  ruban.bas.hidden = o.vraie === null || o.vraie === undefined;
  if (!ruban.bas.hidden) {
    const positionVraie = pourcentageRuban(o.vraie, ECHELLE_RUBAN);
    ruban.vrai.style.left = positionVraie + "%";
    ruban.vrai.setAttribute("data-ancrage", ancrageEtiquette(positionVraie, 22));
    ruban.vraiValeur.textContent = "vraie RUL " + fr(o.vraie, 1);
    description = description + " Vraie RUL : " + fr(o.vraie, 1) + " cycles.";
    if (o.vraie > ECHELLE_RUBAN) {
      // même raison : le losange est collé au bout du ruban alors que la vraie valeur est plus loin
      ruban.vraiValeur.textContent = "vraie RUL " + fr(o.vraie, 1) + " (au-delà de " + ECHELLE_RUBAN + ")";
      description = description + " Cette valeur dépasse l'échelle du ruban : le repère est posé au bout.";
    }
  }
  ruban.element.setAttribute("aria-label", description);
}

/**
 * Trace un graphique de barres horizontales (une barre par modèle).
 * @param {Object} options
 *   - titre {string}, description {string} : le titre et la description accessibles du dessin ;
 *   - largeur {number} : la largeur disponible, en pixels ;
 *   - barres {Array} : {nom, valeur, miseEnAvant} ; une valeur null n'a pas de barre ;
 *   - unite {string} : ce que mesure la barre (« RMSE de test, en cycles ») ;
 *   - tableau {Object} : {legende, entetes, lignes} pour le <details> équivalent.
 * @returns {HTMLElement} La <figure> complète.
 */
export function tracerBarres(options) {
  compteurSvg = compteurSvg + 1;
  const identifiant = "graphique-" + compteurSvg;
  const largeur = Math.max(options.largeur, 280);
  const hauteurLigne = 46;
  const hauteur = options.barres.length * hauteurLigne + 8;
  const margeG = 4;
  const margeD = 64; // place pour écrire la valeur au bout de la barre
  let maximum = 0;
  for (let i = 0; i < options.barres.length; i++) {
    if (options.barres[i].valeur !== null && options.barres[i].valeur > maximum) {
      maximum = options.barres[i].valeur;
    }
  }
  if (maximum <= 0) {
    maximum = 1;
  }
  const svg = creerSvg("svg", { width: largeur, height: hauteur, viewBox: "0 0 " + largeur + " " + hauteur, role: "img", class: "graphique" });
  svg.setAttribute("aria-labelledby", identifiant + "-titre " + identifiant + "-desc");
  const titre = creerSvg("title", { id: identifiant + "-titre" });
  titre.textContent = options.titre;
  const description = creerSvg("desc", { id: identifiant + "-desc" });
  description.textContent = options.description;
  ajouter(svg, [titre, description]);

  for (let i = 0; i < options.barres.length; i++) {
    const barre = options.barres[i];
    const haut = 4 + i * hauteurLigne;
    const nom = creerSvg("text", { x: margeG, y: haut + 14, class: "nom-barre" });
    nom.textContent = barre.nom;
    svg.appendChild(nom);
    if (barre.valeur === null) {
      const absent = creerSvg("text", { x: margeG, y: haut + 34, class: "valeur-barre" });
      absent.textContent = "Chiffre de test non disponible";
      svg.appendChild(absent);
      continue;
    }
    const longueur = Math.max((barre.valeur / maximum) * (largeur - margeG - margeD), 2);
    let classe = "barre";
    if (barre.miseEnAvant) {
      classe = "barre barre-retenue";
    }
    svg.appendChild(creerSvg("rect", { x: margeG, y: haut + 20, width: longueur, height: 18, rx: 2, class: classe }));
    const valeur = creerSvg("text", { x: margeG + longueur + 6, y: haut + 34, class: "valeur-barre" });
    valeur.textContent = fr(barre.valeur, 2);
    svg.appendChild(valeur);
  }

  const figure = creer("figure", "figure-graphique");
  figure.appendChild(creer("figcaption", "legende-barres", options.unite));
  figure.appendChild(svg);
  if (options.tableau) {
    figure.appendChild(creerDetails("Voir les données du graphique (tableau)", creerTableau(options.tableau.legende, options.tableau.entetes, options.tableau.lignes)));
  }
  return figure;
}

/**
 * Écrit le texte d'une ligne de cascade : la valeur, et pour un capteur le SENS en mots (« −1,2 raccourcit »).
 * @param {Object} ligne Une ligne de `calculerCascade`.
 * @returns {string} Le texte.
 */
function texteDeLigne(ligne) {
  if (ligne.type !== "contribution" && ligne.type !== "autres") {
    return fr(ligne.valeur, 1);
  }
  if (ligne.sens === "raccourcit") {
    return frSigne(ligne.valeur, 1) + " raccourcit";
  }
  if (ligne.sens === "allonge") {
    return frSigne(ligne.valeur, 1) + " allonge";
  }
  return "0,0 sans effet";
}

/**
 * Donne le nom court d'une ligne de cascade.
 * @param {Object} ligne Une ligne de `calculerCascade`.
 * @returns {string} Le nom affiché.
 */
function nomDeLigne(ligne) {
  if (ligne.type === "reference") {
    return "Référence";
  }
  if (ligne.type === "prediction") {
    return "Prédiction";
  }
  if (ligne.type === "autres") {
    return "autres variables";
  }
  if (ligne.capteur === "time_cycles") {
    return "âge du moteur";
  }
  return ligne.capteur;
}

/**
 * Dessine une cascade horizontale d'explication : une rangée par ligne de `calculerCascade` (référence, capteurs,
 * autres variables, prédiction). Chaque barre dit son sens EN MOTS (« raccourcit », « allonge ») et par sa
 * direction, pas seulement par sa couleur. Des filets relient la fin d'une barre au début de la suivante.
 * Quand l'axe ne part pas de zéro, les barres de départ et d'arrivée portent une MARQUE DE COUPURE (deux traits obliques) :
 * elles ne sont pas proportionnelles. Sur écran étroit, le nom et la valeur passent AU-DESSUS de chaque barre (pas de colonne
 * de noms : rien ne se chevauche).
 * @param {Object} options
 *   - titre {string}, description {string} : le titre et la description accessibles du dessin ;
 *   - largeur {number} : largeur disponible en pixels ;
 *   - cascade {Object} : le résultat de `calculerCascade` ;
 *   - titreX {string} : titre de l'axe (« RUL prédite (cycles) »).
 * @returns {SVGElement} Le dessin.
 */
export function dessinerCascade(options) {
  compteurSvg = compteurSvg + 1;
  const identifiant = "cascade-" + compteurSvg;
  const largeur = Math.max(options.largeur, 280);
  const cascade = options.cascade;
  const nbLignes = cascade.lignes.length;
  const etroit = largeur < 520;
  let hauteurLigne = 28;
  if (nbLignes > 13) {
    hauteurLigne = 22;
  }
  if (etroit) {
    hauteurLigne = 40; // une ligne de texte au-dessus de chaque barre
  }
  let margeG = Math.min(Math.max(largeur * 0.22, 108), 170); // colonne des noms (écran large)
  if (etroit) {
    margeG = 8;
  }
  const margeD = 12;
  const haut = 6;
  const bas = 44;
  const hauteur = haut + nbLignes * hauteurLigne + bas;
  // l'axe ne part pas de zéro quand c'est utile (voir calculerCascade) : les barres d'extrémité sont alors coupées à gauche
  const minimum = cascade.axeMin;
  const maximum = cascade.axeMax;
  const xMin = margeG;
  const xMax = largeur - margeD;

  const svg = creerSvg("svg", { width: largeur, height: hauteur, viewBox: "0 0 " + largeur + " " + hauteur, role: "img", class: "graphique" });
  svg.setAttribute("aria-labelledby", identifiant + "-titre " + identifiant + "-desc");
  const titre = creerSvg("title", { id: identifiant + "-titre" });
  titre.textContent = options.titre;
  const description = creerSvg("desc", { id: identifiant + "-desc" });
  description.textContent = options.description;
  ajouter(svg, [titre, description]);

  // quadrillage vertical et graduations de l'axe (en cycles)
  const valeurs = graduations(minimum, maximum, Math.max(Math.floor((xMax - xMin) / 90), 3));
  for (let i = 0; i < valeurs.length; i++) {
    const x = echelleLineaire(valeurs[i], minimum, maximum, xMin, xMax);
    svg.appendChild(creerSvg("line", { x1: x, y1: haut, x2: x, y2: haut + nbLignes * hauteurLigne, class: "quadrillage" }));
    const etiquette = creerSvg("text", { x: x, y: haut + nbLignes * hauteurLigne + 16, "text-anchor": "middle", class: "graduation" });
    etiquette.textContent = fr(valeurs[i], 0);
    svg.appendChild(etiquette);
  }
  const titreAxe = creerSvg("text", { x: xMin + (xMax - xMin) / 2, y: hauteur - 8, "text-anchor": "middle", class: "titre-axe" });
  titreAxe.textContent = options.titreX;
  svg.appendChild(titreAxe);
  // la ligne du zéro, quand l'axe passe par zéro
  if (minimum < 0 && maximum > 0) {
    const x0 = echelleLineaire(0, minimum, maximum, xMin, xMax);
    svg.appendChild(creerSvg("line", { x1: x0, y1: haut, x2: x0, y2: haut + nbLignes * hauteurLigne, class: "axe" }));
  }

  for (let i = 0; i < nbLignes; i++) {
    const ligne = cascade.lignes[i];
    const y = haut + i * hauteurLigne;
    const extremite = ligne.type === "reference" || ligne.type === "prediction";
    const gauche = Math.max(Math.min(ligne.debut, ligne.fin), minimum);
    const droite = Math.min(Math.max(ligne.debut, ligne.fin), maximum);
    const x1 = echelleLineaire(gauche, minimum, maximum, xMin, xMax);
    const x2 = echelleLineaire(droite, minimum, maximum, xMin, xMax);
    const largeurBarre = Math.max(x2 - x1, 2);
    // position verticale de la barre : au milieu de la rangée (écran large) ou sous la ligne de texte (écran étroit)
    let yBarre = y + 4;
    let hBarre = hauteurLigne - 8;
    if (etroit) {
      yBarre = y + 21;
      hBarre = 14;
    }
    const milieuBarre = yBarre + hBarre / 2;

    // classe de la barre selon le type et le sens (la couleur n'est jamais seule : voir aussi le texte)
    let classe = "cascade-extremite";
    if (!extremite) {
      classe = "cascade-allonge";
      if (ligne.sens === "raccourcit") {
        classe = "cascade-raccourcit";
      }
    }
    const barre = creerSvg("rect", { x: x1, y: yBarre, width: largeurBarre, height: hBarre, rx: 2, class: classe });
    const infobulle = creerSvg("title");
    infobulle.textContent = ligne.libelle + " : " + fr(ligne.valeur, 1) + " cycles";
    barre.appendChild(infobulle);
    svg.appendChild(barre);

    // marque de coupure sur une barre d'extrémité quand l'axe ne part pas de zéro : deux traits obliques blancs
    if (extremite && cascade.axeCoupe) {
      for (let k = 0; k < 2; k++) {
        const xc = x1 + 6 + k * 5;
        svg.appendChild(creerSvg("line", { x1: xc + 3, y1: yBarre - 1, x2: xc - 3, y2: yBarre + hBarre + 1, class: "cascade-coupure" }));
      }
    }

    const texte = texteDeLigne(ligne);
    const nom = nomDeLigne(ligne);
    if (etroit) {
      // écran étroit : « nom : valeur » au-dessus de la barre, aligné à gauche, sur toute la largeur
      const entete = creerSvg("text", { x: 4, y: y + 15, "text-anchor": "start", class: "nom-barre" });
      entete.textContent = nom + " : " + texte;
      svg.appendChild(entete);
    } else {
      const texteNom = creerSvg("text", { x: margeG - 8, y: milieuBarre + 4, "text-anchor": "end", class: "nom-barre" });
      texteNom.textContent = nom;
      svg.appendChild(texteNom);
      // valeur : dans la barre (en blanc) seulement si elle y tient ; sinon à côté de la barre, à droite ou à gauche
      const largeurTexte = texte.length * 7.2 + 8;
      let xTexte = x2 + 6;
      let ancre = "start";
      let classeTexte = "valeur-barre";
      if (extremite && largeurBarre >= largeurTexte + 24) {
        xTexte = x2 - 6;
        ancre = "end";
        classeTexte = "valeur-barre valeur-interieure";
      } else if (xTexte + largeurTexte > largeur - 2) {
        ancre = "end";
        if (largeurBarre >= largeurTexte + 16) {
          // pas de place à droite, et la barre est assez longue : le texte entre dans la barre (en blanc), sans toucher le nom
          xTexte = x2 - 6;
          classeTexte = "valeur-barre valeur-interieure";
        } else if (x1 - 6 - largeurTexte >= margeG) {
          xTexte = x1 - 6;
        } else {
          xTexte = x1 + 6; // dernier recours : au début de la barre, quitte à dépasser sa fin
          ancre = "start";
        }
      }
      const valeurTexte = creerSvg("text", { x: xTexte, y: milieuBarre + 4, "text-anchor": ancre, class: classeTexte });
      valeurTexte.textContent = texte;
      svg.appendChild(valeurTexte);
    }

    // filet entre la fin de cette barre et le début de la suivante
    if (i < nbLignes - 2) {
      const xFin = echelleLineaire(ligne.fin, minimum, maximum, xMin, xMax);
      svg.appendChild(creerSvg("line", { x1: xFin, y1: yBarre + hBarre, x2: xFin, y2: y + hauteurLigne + (yBarre - y), class: "cascade-filet" }));
    }
  }
  return svg;
}

/**
 * Dessine la bande « quels cycles récents pèsent » : une petite barre verticale par cycle de la fenêtre du réseau
 * (vers le haut : le cycle allonge la RUL prédite ; vers le bas : il la raccourcit).
 * @param {Object} options
 *   - titre {string}, description {string} : le titre et la description accessibles ;
 *   - largeur {number} : largeur disponible en pixels ;
 *   - cycles {Array<number>} : le numéro de cycle de chaque pas de la fenêtre ;
 *   - valeurs {Array<number>} : la contribution de chaque pas, en cycles.
 * @returns {SVGElement} Le dessin.
 */
export function dessinerBandeFenetre(options) {
  compteurSvg = compteurSvg + 1;
  const identifiant = "bande-" + compteurSvg;
  const largeur = Math.max(options.largeur, 260);
  const hauteur = 130;
  const margeG = 40;
  const margeD = 8;
  const haut = 8;
  const bas = 42; // deux lignes de texte sous les barres : les numéros de cycle, puis le titre de l'axe, sans se toucher
  const zoneH = hauteur - haut - bas;
  let maximum = 0.001;
  for (let i = 0; i < options.valeurs.length; i++) {
    maximum = Math.max(maximum, Math.abs(options.valeurs[i]));
  }
  const yZero = haut + zoneH / 2;
  const pas = (largeur - margeG - margeD) / options.valeurs.length;
  const svg = creerSvg("svg", { width: largeur, height: hauteur, viewBox: "0 0 " + largeur + " " + hauteur, role: "img", class: "graphique" });
  svg.setAttribute("aria-labelledby", identifiant + "-titre " + identifiant + "-desc");
  const titre = creerSvg("title", { id: identifiant + "-titre" });
  titre.textContent = options.titre;
  const description = creerSvg("desc", { id: identifiant + "-desc" });
  description.textContent = options.description;
  ajouter(svg, [titre, description]);
  svg.appendChild(creerSvg("line", { x1: margeG, y1: yZero, x2: largeur - margeD, y2: yZero, class: "axe" }));
  const haute = creerSvg("text", { x: margeG - 6, y: haut + 10, "text-anchor": "end", class: "graduation" });
  haute.textContent = "+" + fr(maximum, 1);
  svg.appendChild(haute);
  const basse = creerSvg("text", { x: margeG - 6, y: haut + zoneH, "text-anchor": "end", class: "graduation" });
  basse.textContent = "−" + fr(maximum, 1);
  svg.appendChild(basse);
  for (let i = 0; i < options.valeurs.length; i++) {
    const valeur = options.valeurs[i];
    const hauteurBarre = (Math.abs(valeur) / maximum) * (zoneH / 2);
    let y = yZero;
    let classe = "cascade-allonge";
    if (valeur >= 0) {
      y = yZero - hauteurBarre;
    } else {
      classe = "cascade-raccourcit";
    }
    const barre = creerSvg("rect", { x: margeG + i * pas + 1, y: y, width: Math.max(pas - 2, 1), height: Math.max(hauteurBarre, 1), class: classe });
    const infobulle = creerSvg("title");
    infobulle.textContent = "Cycle " + options.cycles[i] + " : " + frSigne(valeur, 2) + " cycles";
    barre.appendChild(infobulle);
    svg.appendChild(barre);
  }
  // numéros de cycle : le premier, le milieu et le dernier de la fenêtre
  const reperes = [0, Math.floor((options.valeurs.length - 1) / 2), options.valeurs.length - 1];
  for (let i = 0; i < reperes.length; i++) {
    const etiquette = creerSvg("text", { x: margeG + reperes[i] * pas + pas / 2, y: haut + zoneH + 16, "text-anchor": "middle", class: "graduation" });
    etiquette.textContent = String(options.cycles[reperes[i]]);
    svg.appendChild(etiquette);
  }
  const titreAxe = creerSvg("text", { x: margeG + (largeur - margeG - margeD) / 2, y: hauteur - 4, "text-anchor": "middle", class: "titre-axe" });
  titreAxe.textContent = "Cycle";
  svg.appendChild(titreAxe);
  return svg;
}

/**
 * Dessine des barres horizontales SIGNÉES (vers la droite : positif ; vers la gauche : négatif) autour d'une ligne du zéro.
 * @param {Object} options
 *   - titre {string}, description {string} : le titre et la description accessibles ;
 *   - largeur {number} : largeur disponible en pixels ;
 *   - barres {Array} : {nom, valeur, texte} (le texte est écrit au bout de la barre).
 * @returns {SVGElement} Le dessin.
 */
export function dessinerBarresSignees(options) {
  compteurSvg = compteurSvg + 1;
  const identifiant = "signees-" + compteurSvg;
  const largeur = Math.max(options.largeur, 280);
  const etroit = largeur < 520;
  let hauteurLigne = 26;
  if (etroit) {
    hauteurLigne = 40; // « nom : valeur » au-dessus de chaque barre
  }
  const hauteur = options.barres.length * hauteurLigne + 8;
  let margeG = Math.min(Math.max(largeur * 0.25, 110), 170);
  if (etroit) {
    margeG = 8;
  }
  let maximum = 0.001;
  for (let i = 0; i < options.barres.length; i++) {
    maximum = Math.max(maximum, Math.abs(options.barres[i].valeur));
  }
  // de la place pour écrire le texte de chaque barre (écran large) : l'axe est un peu plus large que le plus grand écart
  const demiLargeur = (largeur - margeG - 8) / 2;
  const x0 = margeG + demiLargeur;
  let echelle = (demiLargeur * 0.62) / maximum;
  if (etroit) {
    echelle = (demiLargeur * 0.95) / maximum; // le texte est au-dessus : les barres peuvent occuper toute la demi-largeur
  }
  const svg = creerSvg("svg", { width: largeur, height: hauteur, viewBox: "0 0 " + largeur + " " + hauteur, role: "img", class: "graphique" });
  svg.setAttribute("aria-labelledby", identifiant + "-titre " + identifiant + "-desc");
  const titre = creerSvg("title", { id: identifiant + "-titre" });
  titre.textContent = options.titre;
  const description = creerSvg("desc", { id: identifiant + "-desc" });
  description.textContent = options.description;
  ajouter(svg, [titre, description]);
  svg.appendChild(creerSvg("line", { x1: x0, y1: 2, x2: x0, y2: hauteur - 2, class: "axe" }));
  for (let i = 0; i < options.barres.length; i++) {
    const barre = options.barres[i];
    const y = 4 + i * hauteurLigne;
    const longueur = Math.abs(barre.valeur) * echelle;
    let classe = "cascade-allonge";
    let x = x0;
    if (barre.valeur < 0) {
      classe = "cascade-raccourcit";
      x = x0 - longueur;
    }
    let yBarre = y + 3;
    let hBarre = hauteurLigne - 8;
    if (etroit) {
      yBarre = y + 21;
      hBarre = 14;
    }
    svg.appendChild(creerSvg("rect", { x: x, y: yBarre, width: Math.max(longueur, 1.5), height: hBarre, rx: 2, class: classe }));
    if (etroit) {
      const entete = creerSvg("text", { x: 4, y: y + 15, "text-anchor": "start", class: "nom-barre" });
      entete.textContent = barre.nom + " : " + barre.texte;
      svg.appendChild(entete);
      continue;
    }
    const nom = creerSvg("text", { x: margeG - 8, y: y + 16, "text-anchor": "end", class: "nom-barre" });
    nom.textContent = barre.nom;
    svg.appendChild(nom);
    let xTexte = x0 + longueur + 6;
    let ancre = "start";
    if (barre.valeur < 0) {
      xTexte = x0 - longueur - 6;
      ancre = "end";
    }
    const valeur = creerSvg("text", { x: xTexte, y: y + 16, "text-anchor": ancre, class: "valeur-barre" });
    valeur.textContent = barre.texte;
    svg.appendChild(valeur);
  }
  return svg;
}
