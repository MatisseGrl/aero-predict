// statuts.js : les deux familles de « statuts » montrées par la page.
//
// 1. Le statut d'un ÉLÉMENT montré (réel, simulé, préenregistré, fourni par un tiers, non fonctionnel) : consigne de la
//    soutenance, chaque élément montré dit ce qu'il est. Mêmes cinq mots que app/commun.py (COULEURS_STATUTS).
// 2. Le statut d'une ALERTE (alerte manquée, alerte correcte, fausse alerte, rien à signaler) : src/alertes.py.
//
// Jamais une information portée par la seule couleur : chaque badge écrit son mot, et un symbole accompagne la couleur.

import { creer, ajouter } from "./outils.js";
import { ALERTE_MANQUEE, ALERTE_CORRECTE, FAUSSE_ALERTE, RIEN_A_SIGNALER } from "./pur.js";

// ---- Statuts des éléments (mots identiques à app/commun.py et à api/principal.py) ----
export const STATUT_REEL = "réel";
export const STATUT_SIMULE = "simulé";
export const STATUT_PREENREGISTRE = "préenregistré";
export const STATUT_TIERS = "fourni par un tiers";
export const STATUT_NON_FONCTIONNEL = "non fonctionnel";

// Titre de la section de statuts, identique dans chaque onglet (consigne du jury : elle reste toujours visible, discrète).
export const TITRE_STATUTS = "Ce qui est réel, simulé ou préenregistré";

// Classe CSS et symbole de chaque statut (les couleurs sont dans style.css, foncées pour le contraste AA).
const APPARENCE_STATUTS = {};
APPARENCE_STATUTS[STATUT_REEL] = { classe: "statut-reel", symbole: "●" };
APPARENCE_STATUTS[STATUT_SIMULE] = { classe: "statut-simule", symbole: "◐" };
APPARENCE_STATUTS[STATUT_PREENREGISTRE] = { classe: "statut-preenregistre", symbole: "▣" };
APPARENCE_STATUTS[STATUT_TIERS] = { classe: "statut-tiers", symbole: "◆" };
APPARENCE_STATUTS[STATUT_NON_FONCTIONNEL] = { classe: "statut-non-fonctionnel", symbole: "✕" };

/**
 * Fabrique le petit badge d'un statut d'élément (« ● réel »).
 * @param {string} statut L'un des cinq statuts ci-dessus.
 * @returns {HTMLElement} Le badge.
 */
export function creerBadgeStatut(statut) {
  let apparence = { classe: "statut-preenregistre", symbole: "▣" };
  if (APPARENCE_STATUTS[statut]) {
    apparence = APPARENCE_STATUTS[statut];
  }
  const badge = creer("span", "badge " + apparence.classe);
  badge.appendChild(creer("span", "badge-symbole", apparence.symbole));
  badge.appendChild(document.createTextNode(" " + statut));
  // le symbole est décoratif : le mot du statut suffit aux lecteurs d'écran
  badge.firstChild.setAttribute("aria-hidden", "true");
  return badge;
}

/**
 * Remplit la section de statuts d'un onglet (« Ce qui est réel, simulé ou préenregistré »).
 * @param {HTMLElement} conteneur L'élément à remplir (il est vidé d'abord).
 * @param {Array<Object>} elements La liste {noms, statut, source} : venue de l'API (champ « statuts ») et de la page.
 * @returns {void}
 */
export function afficherStatuts(conteneur, elements) {
  while (conteneur.firstChild) {
    conteneur.removeChild(conteneur.firstChild);
  }
  conteneur.appendChild(creer("h3", "statuts-titre", TITRE_STATUTS));
  const liste = creer("ul", "statuts-liste");
  // on n'affiche pas deux fois le même groupe d'éléments (même nom, même statut)
  const dejaVus = {};
  for (let i = 0; i < elements.length; i++) {
    const cle = elements[i].noms + "|" + elements[i].statut;
    if (dejaVus[cle]) {
      continue;
    }
    dejaVus[cle] = true;
    const ligne = creer("li", "statuts-ligne");
    ajouter(ligne, [
      creerBadgeStatut(elements[i].statut),
      creer("span", "statuts-noms", " " + elements[i].noms + " : "),
      creer("span", "statuts-source", elements[i].source),
    ]);
    liste.appendChild(ligne);
  }
  conteneur.appendChild(liste);
}

// ---- Statuts d'alerte ----
// Les libellés (pur.js) et leurs explications ci-dessous sont COPIÉS MOT POUR MOT de src/donnees_demo.py
// (LIBELLES_STATUTS et EXPLICATIONS_STATUTS), eux-mêmes fondés sur les quatre statuts de src/alertes.py.
export const EXPLICATIONS_ALERTE = {};
EXPLICATIONS_ALERTE[ALERTE_MANQUEE] = "Moteur proche de la panne, pas d'alerte : le cas dangereux.";
EXPLICATIONS_ALERTE[ALERTE_CORRECTE] = "Moteur proche de la panne, alerte émise.";
EXPLICATIONS_ALERTE[FAUSSE_ALERTE] = "Alerte alors que le moteur a de la marge : maintenance trop tôt, sans risque.";
EXPLICATIONS_ALERTE[RIEN_A_SIGNALER] = "Moteur avec de la marge, pas d'alerte.";

const APPARENCE_ALERTES = {};
APPARENCE_ALERTES[ALERTE_MANQUEE] = { classe: "alerte-manquee", symbole: "⚠" };
APPARENCE_ALERTES[ALERTE_CORRECTE] = { classe: "alerte-correcte", symbole: "✓" };
APPARENCE_ALERTES[FAUSSE_ALERTE] = { classe: "alerte-fausse", symbole: "◌" };
APPARENCE_ALERTES[RIEN_A_SIGNALER] = { classe: "alerte-rien", symbole: "–" };

/**
 * Fabrique le badge d'un statut d'alerte, avec son explication visible juste à côté (pas seulement au survol).
 * @param {string} libelle L'un des quatre libellés.
 * @returns {HTMLElement} Le badge.
 */
export function creerBadgeAlerte(libelle) {
  const apparence = APPARENCE_ALERTES[libelle];
  const badge = creer("span", "badge " + apparence.classe);
  const symbole = creer("span", "badge-symbole", apparence.symbole);
  symbole.setAttribute("aria-hidden", "true");
  badge.appendChild(symbole);
  badge.appendChild(document.createTextNode(" " + libelle));
  return badge;
}
