// principal.js : point d'entrée de la page. Il affiche l'état du service (bandeau du haut), gère les six onglets au clavier
// et démarre chaque onglet. Pour ajouter un onglet : une entrée dans ONGLETS, un bouton et un panneau dans index.html.
//
// Navigation entre onglets depuis un autre module (sans l'importer) : on envoie un événement sur `document`.
//   - « aero:ouvrir-onglet » avec detail {onglet: "suivi" | "banc" | "comparaison" | "explication" | "historique" | "supervision"} ;
//   - « aero:ouvrir-historique » avec detail {idMoteur} : ouvre l'onglet Historique sur ce moteur de la base.

import { creer, vider, ajouter, fr } from "./outils.js";
import { nombreEtNom } from "./pur.js";
import { lireSante, chargerConfig, adresseApi, ErreurApi } from "./appels.js";
import { demarrerSuivi, ouvrirSuivi } from "./suivi.js";
import { demarrerBanc, ouvrirBanc } from "./banc.js";
import { demarrerComparaison, ouvrirComparaison } from "./comparaison.js";
import { demarrerExplication, ouvrirExplication, lancerExplication } from "./expliquer.js";
import { demarrerHistorique, ouvrirHistorique, ouvrirHistoriqueSur } from "./historique.js";
import { demarrerSupervision, ouvrirSupervision } from "./supervision.js";

// Les six onglets, dans l'ordre d'affichage : nom court, identifiant du bouton, identifiant du panneau, et ce qu'on fait
// quand on l'ouvre (ou null).
const ONGLETS = [
  { nom: "suivi", bouton: "onglet-suivi", panneau: "panneau-suivi", ouverture: ouvrirSuivi },
  { nom: "banc", bouton: "onglet-banc", panneau: "panneau-banc", ouverture: ouvrirBanc },
  { nom: "comparaison", bouton: "onglet-comparaison", panneau: "panneau-comparaison", ouverture: ouvrirComparaison },
  { nom: "explication", bouton: "onglet-explication", panneau: "panneau-explication", ouverture: ouvrirExplication },
  { nom: "historique", bouton: "onglet-historique", panneau: "panneau-historique", ouverture: ouvrirHistorique },
  { nom: "supervision", bouton: "onglet-supervision", panneau: "panneau-supervision", ouverture: ouvrirSupervision },
];

/**
 * Cherche la position d'un onglet dans ONGLETS d'après son nom court.
 * @param {string} nom « suivi », « banc », « comparaison », « explication », « historique » ou « supervision ».
 * @returns {number} La position, ou -1 si le nom est inconnu.
 */
function positionOnglet(nom) {
  for (let i = 0; i < ONGLETS.length; i++) {
    if (ONGLETS[i].nom === nom) {
      return i;
    }
  }
  return -1;
}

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
 * Fabrique la pastille « point + texte » de l'état du service.
 * @param {string} classe La classe de l'état : « service-ok », « service-degrade », « service-panne » ou « service-attente ».
 * @param {string} texte Le texte court (« Service en ordre »).
 * @returns {HTMLElement} La pastille.
 */
function creerPastilleService(classe, texte) {
  const pastille = creer("span", "service " + classe);
  const point = creer("span", "service-point");
  point.setAttribute("aria-hidden", "true");
  ajouter(pastille, [point, creer("span", "", texte)]);
  return pastille;
}

/**
 * Affiche l'état du service dans le bandeau : une pastille courte (« Service en ordre »), le détail dans un <details>
 * (adresse de l'API, version, modèles, base de données, remarques), ou « Service injoignable » avec un bouton pour réessayer.
 * @returns {Promise<void>}
 */
async function afficherSante() {
  const zone = document.getElementById("etat-service");
  vider(zone);
  zone.appendChild(creerPastilleService("service-attente", "Vérification du service (le premier appel charge les modèles)"));
  try {
    const sante = await lireSante();
    vider(zone);
    let classe = "service-ok";
    let mot = "Service en ordre";
    if (sante.statut !== "ok") {
      classe = "service-degrade";
      mot = "Service dégradé";
    }
    const details = creer("details", "service-details");
    const resume = creer("summary");
    resume.appendChild(creerPastilleService(classe, mot));
    details.appendChild(resume);

    const panneau = creer("div", "service-panneau");
    const nbOrigine = compterModeles(sante.modeles.origine_connue);
    const nbSans = compterModeles(sante.modeles.sans_origine);
    // où se font les calculs : le serveur qui sert la page, ou l'API d'une autre adresse (config.json)
    let lieu = "Calculs faits par ce serveur.";
    if (adresseApi() !== "") {
      lieu = "Calculs faits par l'API à l'adresse " + adresseApi() + ".";
    }
    panneau.appendChild(creer("p", "", lieu));
    panneau.appendChild(creer("p", "", "Version du code : " + sante.commit + "."));
    panneau.appendChild(creer("p", "", (nbOrigine + nbSans) + " modèles disponibles : " + nbOrigine + " avec le premier vol connu, " + nbSans + " sans origine."));
    if (sante.base) {
      let phraseBase = "Base de données : " + fr(sante.base.nb_moteurs, 0) + " moteurs, " + fr(sante.base.nb_predictions, 0) + " prédictions, " + fr(sante.base.nb_alertes, 0) + " alertes enregistrés.";
      if (!sante.base.active) {
        phraseBase = "Base de données inaccessible : les suivis ne sont pas enregistrés.";
      }
      panneau.appendChild(creer("p", "", phraseBase));
      if (sante.base.remarque) {
        panneau.appendChild(creer("p", "note", "Base : " + sante.base.remarque));
      }
    }
    if (sante.remarques.length > 0) {
      panneau.appendChild(creer("p", "notice-titre", nombreEtNom(sante.remarques.length, "remarque", "remarques") + " sur les modèles"));
      const liste = creer("ul", "avertissements");
      for (let i = 0; i < sante.remarques.length; i++) {
        liste.appendChild(creer("li", "", sante.remarques[i]));
      }
      panneau.appendChild(liste);
    }
    details.appendChild(panneau);
    zone.appendChild(details);
  } catch (erreur) {
    vider(zone);
    let message = "Une erreur inattendue s'est produite dans la page.";
    if (erreur instanceof ErreurApi) {
      message = erreur.message;
    }
    const bloc = creer("div", "service-erreur");
    bloc.setAttribute("role", "alert");
    const bouton = creer("button", "bouton", "Réessayer");
    bouton.type = "button";
    bouton.addEventListener("click", afficherSante);
    ajouter(bloc, [creerPastilleService("service-panne", "Service injoignable"), creer("span", "", message), bouton]);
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
 * Branche le bouton « Expliquer ce cycle » de l'onglet Diagnostic : il ouvre l'onglet Explication avec le moteur et le
 * cycle courants et lance le calcul (un seul appel, à la demande).
 * @returns {void}
 */
function brancherBoutonExpliquer() {
  const bouton = document.getElementById("btn-expliquer");
  bouton.addEventListener("click", function () {
    if (bouton.getAttribute("aria-disabled") === "true") {
      return;
    }
    ouvrirOnglet(positionOnglet("explication"), true);
    lancerExplication();
  });
}

/**
 * Écoute les deux événements de navigation envoyés par les autres modules (voir l'en-tête de ce fichier).
 * @returns {void}
 */
function brancherNavigation() {
  document.addEventListener("aero:ouvrir-onglet", function (evenement) {
    const nom = evenement.detail && evenement.detail.onglet;
    const position = positionOnglet(nom);
    if (position !== -1) {
      ouvrirOnglet(position, true);
    }
  });
  document.addEventListener("aero:ouvrir-historique", function (evenement) {
    ouvrirOnglet(positionOnglet("historique"), true);
    if (evenement.detail && evenement.detail.idMoteur) {
      ouvrirHistoriqueSur(evenement.detail.idMoteur);
    }
  });
}

/**
 * Démarre la page : lit d'abord config.json (adresse de l'API), puis branche les onglets et lance les premiers appels.
 * @returns {Promise<void>}
 */
async function demarrer() {
  const configOk = await chargerConfig();
  brancherOnglets();
  brancherNavigation();
  if (!configOk) {
    // adresse de l'API invalide : aucun appel ne part ; le bandeau affiche le message d'erreur (voir appels.js)
    afficherSante();
    return;
  }
  brancherBoutonExpliquer();
  demarrerExplication();
  demarrerSupervision();
  demarrerComparaison();
  demarrerBanc();
  demarrerHistorique();
  afficherSante();
  demarrerSuivi();
}

demarrer();
