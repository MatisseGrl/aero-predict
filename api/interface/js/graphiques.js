// graphiques.js : tracés SVG faits à la main (aucune bibliothèque). Deux graphiques : des courbes et des barres.
//
// Chaque graphique est une <figure> qui contient : une légende (liste HTML), le dessin SVG avec un titre et une
// description accessibles (role="img"), et un tableau des mêmes données dans un <details> (lecture au clavier,
// lecteurs d'écran). Les dimensions du SVG sont les dimensions réelles en pixels : le texte garde sa taille sur mobile.

import { creer, creerSvg, ajouter, creerTableau, creerDetails, fr } from "./outils.js";

// Marges autour de la zone de tracé des courbes, en pixels.
const MARGE_GAUCHE = 46;
const MARGE_DROITE = 14;
const MARGE_HAUT = 12;
const MARGE_BAS = 44;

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
function graduations(minimum, maximum, nbGraduations) {
  const pas = pasAgreable(maximum - minimum, nbGraduations);
  const valeurs = [];
  let valeur = Math.ceil(minimum / pas) * pas;
  while (valeur <= maximum + pas * 0.001) {
    valeurs.push(valeur);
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
      echantillon.appendChild(creerSvg("rect", { x: 1, y: 2, width: 32, height: 10, fill: entree.couleur, "fill-opacity": 0.22 }));
    } else {
      const trait = creerSvg("line", { x1: 1, y1: 7, x2: 33, y2: 7, stroke: entree.couleur, "stroke-width": entree.epaisseur });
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
    svg.appendChild(creerSvg("path", { d: chemin + "Z", fill: options.bande.couleur, "fill-opacity": 0.2, stroke: "none" }));
  }

  // lignes horizontales (seuil d'alerte), avec leur nom écrit sur le dessin
  for (let i = 0; i < options.lignes.length; i++) {
    const ligne = options.lignes[i];
    if (ligne.y > ymax) {
      continue;
    }
    const y = posY(ligne.y);
    svg.appendChild(creerSvg("line", { x1: MARGE_GAUCHE, y1: y, x2: largeur - MARGE_DROITE, y2: y, stroke: ligne.couleur, "stroke-width": 2, "stroke-dasharray": "6 4" }));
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
    const trait = creerSvg("path", { d: chemin, fill: "none", stroke: serie.couleur, "stroke-width": serie.epaisseur, "stroke-linejoin": "round", "stroke-linecap": "round" });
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
      svg.appendChild(creerSvg("circle", { cx: posX(serie.points[i].x), cy: posY(serie.points[i].y), r: 4.5, fill: "#ffffff", stroke: serie.couleur, "stroke-width": 2.5 }));
    }
    // étiquette au bout de la courbe (la vraie RUL se lit sans la couleur)
    if (serie.etiquetteFin) {
      const dernier = serie.points[serie.points.length - 1];
      const etiquette = creerSvg("text", { x: Math.min(posX(dernier.x), largeur - MARGE_DROITE - 2), y: posY(dernier.y) - 10, "text-anchor": "end", class: "etiquette-courbe" });
      etiquette.setAttribute("fill", serie.couleur);
      etiquette.textContent = serie.etiquetteFin;
      svg.appendChild(etiquette);
    }
  }
  return svg;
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
