// principal.js : point d'entrée de la page. Il affiche l'état du service (en-tête), gère les onglets au clavier et
// démarre les deux onglets. Pour ajouter un onglet : une entrée dans ONGLETS, un bouton et un panneau dans index.html.

import { creer, vider, ajouter } from "./outils.js";
import { lireSante, chargerConfig, adresseApi, ErreurApi } from "./appels.js";
import { demarrerSuivi } from "./suivi.js";
import { demarrerComparaison, ouvrirComparaison } from "./comparaison.js";
import { demarrerExplication, ouvrirExplication, lancerExplication } from "./expliquer.js";
import { demarrerSupervision, ouvrirSupervision } from "./supervision.js";

// Les onglets : identifiant du bouton, identifiant du panneau, et ce qu'on fait quand on l'ouvre (ou null).
const ONGLETS = [
  { bouton: "onglet-suivi", panneau: "panneau-suivi", ouverture: null },
  { bouton: "onglet-comparaison", panneau: "panneau-comparaison", ouverture: ouvrirComparaison },
  { bouton: "onglet-explication", panneau: "panneau-explication", ouverture: ouvrirExplication },
  { bouton: "onglet-supervision", panneau: "panneau-supervision", ouverture: ouvrirSupervision },
];

/**
 * Compte les modèles disponibles dans la réponse de /sante, pour un mode.
 * @param {Object} modelesDuMode {FD001: [clés...], ...}.
 * @returns {number} Le nombre total de modèles, tous sous-jeux confondus.
 */
function compterModeles(modelesDuMode) {
  let total = 0;
  const sousJeux = Object.keys(modelesDuMode);
  for (let i = 0; i < sousJeux.length; i++) {
    total = total + modelesDuMode[sousJeux[i]].length;
  }
  return total;
}

/**
 * Affiche l'état du service dans l'en-tête (ou « API injoignable »).
 * @returns {Promise<void>}
 */
async function afficherSante() {
  const zone = document.getElementById("etat-service");
  vider(zone);
  zone.appendChild(creer("p", "service-attente", "Vérification du service (le premier appel charge les modèles)…"));
  try {
    const sante = await lireSante();
    vider(zone);
    let classe = "service service-ok";
    let mot = "● Service en ordre";
    if (sante.statut !== "ok") {
      classe = "service service-degrade";
      mot = "▲ Service dégradé";
    }
    const ligne = creer("p", classe);
    ligne.appendChild(creer("strong", "", mot));
    const nbOrigine = compterModeles(sante.modeles.origine_connue);
    const nbSans = compterModeles(sante.modeles.sans_origine);
    // où se font les calculs : le serveur qui sert la page, ou l'API d'une autre adresse (config.json)
    let lieu = "API : ce serveur";
    if (adresseApi() !== "") {
      lieu = "API : " + adresseApi();
    }
    ligne.appendChild(document.createTextNode(" · " + lieu));
    ligne.appendChild(document.createTextNode(" · commit " + sante.commit + " · " + (nbOrigine + nbSans) + " modèles"));
    ligne.setAttribute("title", "Premier vol connu : " + nbOrigine + " modèles ; sans origine : " + nbSans + " modèles.");
    if (sante.remarques.length > 0) {
      const details = creer("details", "details details-sante");
      details.appendChild(creer("summary", "", sante.remarques.length + " remarque(s) sur les modèles"));
      const liste = creer("ul", "avertissements");
      for (let i = 0; i < sante.remarques.length; i++) {
        liste.appendChild(creer("li", "", sante.remarques[i]));
      }
      details.appendChild(liste);
      ligne.appendChild(details);
    }
    zone.appendChild(ligne);
  } catch (erreur) {
    vider(zone);
    let message = "Une erreur inattendue s'est produite dans la page.";
    if (erreur instanceof ErreurApi) {
      message = erreur.message;
    }
    const bloc = creer("div", "service service-panne");
    bloc.setAttribute("role", "alert");
    const bouton = creer("button", "bouton", "Réessayer");
    bouton.type = "button";
    bouton.addEventListener("click", afficherSante);
    ajouter(bloc, [creer("strong", "", "✕ " + message + " "), bouton]);
    zone.appendChild(bloc);
  }
}

/**
 * Ouvre un onglet : montre son panneau, cache les autres, met à jour les attributs ARIA.
 * @param {number} indice La position de l'onglet dans ONGLETS.
 * @param {boolean} donnerLeFocus Vrai pour mettre le focus sur le bouton (navigation au clavier).
 * @returns {void}
 */
function ouvrirOnglet(indice, donnerLeFocus) {
  for (let i = 0; i < ONGLETS.length; i++) {
    const bouton = document.getElementById(ONGLETS[i].bouton);
    const panneau = document.getElementById(ONGLETS[i].panneau);
    const actif = i === indice;
    bouton.setAttribute("aria-selected", String(actif));
    bouton.tabIndex = -1;
    if (actif) {
      bouton.tabIndex = 0;
    }
    panneau.hidden = !actif;
  }
  if (donnerLeFocus) {
    document.getElementById(ONGLETS[indice].bouton).focus();
  }
  if (ONGLETS[indice].ouverture) {
    ONGLETS[indice].ouverture();
  }
}

/**
 * Branche les onglets : clic, flèches gauche/droite, Début et Fin.
 * @returns {void}
 */
function brancherOnglets() {
  for (let i = 0; i < ONGLETS.length; i++) {
    const bouton = document.getElementById(ONGLETS[i].bouton);
    bouton.addEventListener("click", function () {
      ouvrirOnglet(i, false);
    });
    bouton.addEventListener("keydown", function (evenement) {
      let cible = -1;
      if (evenement.key === "ArrowRight") {
        cible = (i + 1) % ONGLETS.length;
      } else if (evenement.key === "ArrowLeft") {
        cible = (i + ONGLETS.length - 1) % ONGLETS.length;
      } else if (evenement.key === "Home") {
        cible = 0;
      } else if (evenement.key === "End") {
        cible = ONGLETS.length - 1;
      }
      if (cible !== -1) {
        evenement.preventDefault();
        ouvrirOnglet(cible, true);
      }
    });
  }
}

/**
 * Branche le bouton « Expliquer ce cycle » de l'onglet « Suivre un moteur » : il ouvre l'onglet d'explication avec le
 * moteur et le cycle courants et lance le calcul (un seul appel, à la demande).
 * @returns {void}
 */
function brancherBoutonExpliquer() {
  const bouton = document.getElementById("btn-expliquer");
  bouton.addEventListener("click", function () {
    if (bouton.getAttribute("aria-disabled") === "true") {
      return;
    }
    ouvrirOnglet(2, true);
    lancerExplication();
  });
}

/**
 * Démarre la page : lit d'abord config.json (adresse de l'API), puis branche les onglets et lance les premiers appels.
 * @returns {Promise<void>}
 */
async function demarrer() {
  const configOk = await chargerConfig();
  brancherOnglets();
  if (!configOk) {
    // adresse de l'API invalide : aucun appel ne part ; l'en-tête affiche le message d'erreur (voir appels.js)
    afficherSante();
    return;
  }
  brancherBoutonExpliquer();
  demarrerExplication();
  demarrerSupervision();
  demarrerComparaison();
  afficherSante();
  demarrerSuivi();
}

demarrer();
