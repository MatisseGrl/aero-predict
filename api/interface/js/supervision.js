// supervision.js : l'onglet « Supervision ». Il montre la boîte de la GMAO SIMULÉE et le journal du serveur, ainsi que la
// façon dont l'API est protégée (bloc « securite » de GET /sante, résumé en mots).
//
// DEUX clés distinctes, saisies dans des champs de type password et gardées dans sessionStorage seulement (voir appels.js :
// elles disparaissent à la fermeture de l'onglet et ne sont écrites dans aucun fichier) :
//   - la clé de SUPERVISION, envoyée en X-API-Key aux seules routes /supervision/... ;
//   - la clé de CONSULTATION (déploiement privé), envoyée aux seules routes de lecture et de prédiction, jamais à /sante.
// Le second champ n'apparaît que si /sante dit que l'API exige une clé de consultation.
// Les messages du journal peuvent citer un fichier déposé : tout est posé en texte brut (textContent), jamais en HTML.

import { creer, vider, fr, creerTableau } from "./outils.js";
import {
  lireAlertes, lireJournal, lireSante, consultationExigee, ErreurApi, estAnnulation,
  lireCleSupervision, poserCleSupervision, lireCleConsultation, poserCleConsultation,
} from "./appels.js";
import { afficherStatuts, creerBadgeStatut } from "./statuts.js";

const NB_CARACTERES_DETAIL = 160; // longueur maximale du « détail » d'une ligne de journal affichée

const etat = {
  controleur: null, // AbortController des requêtes en cours
  generation: 0, // augmente à chaque actualisation : une réponse tardive est ignorée
  dejaCharge: false, // l'onglet a-t-il déjà été rempli une fois ?
};

const el = {};

/**
 * Récupère les éléments de la page par leur identifiant.
 * @returns {void}
 */
function trouverElements() {
  const ids = {
    erreur: "sup-erreur", cle: "sup-cle", cleConsultation: "sup-cle-consultation", blocConsultation: "sup-bloc-consultation",
    oublier: "sup-oublier", nombre: "sup-nb", actualiser: "sup-actualiser",
    chargement: "sup-chargement", securite: "sup-securite", badgeAlertes: "sup-badge-alertes", badgeJournal: "sup-badge-journal",
    tableAlertes: "sup-table-alertes", tableJournal: "sup-table-journal", statuts: "statuts-supervision",
  };
  const noms = Object.keys(ids);
  for (let i = 0; i < noms.length; i++) {
    el[noms[i]] = document.getElementById(ids[noms[i]]);
  }
}

/**
 * Écrit l'horodatage d'une ligne en « jj/mm hh:mm:ss » (le texte du serveur est ISO 8601).
 * @param {string} horodatage Par exemple « 2026-12-09T16:01:07.619+01:00 ».
 * @returns {string} Par exemple « 09/12 16:01:07 » ; le texte d'origine s'il n'a pas ce format.
 */
function heureCourte(horodatage) {
  const texte = String(horodatage);
  if (texte.length < 19) {
    return texte;
  }
  return texte.slice(8, 10) + "/" + texte.slice(5, 7) + " " + texte.slice(11, 19);
}

/**
 * Résume un événement du journal en une ligne « champ=valeur, ... » (sans l'horodatage ni le type), coupée si trop longue.
 * @param {Object} evenement L'événement du journal.
 * @returns {string} Le résumé, en texte brut.
 */
function detailEvenement(evenement) {
  const morceaux = [];
  const noms = Object.keys(evenement);
  for (let i = 0; i < noms.length; i++) {
    if (noms[i] === "horodatage" || noms[i] === "type") {
      continue;
    }
    let valeur = evenement[noms[i]];
    if (typeof valeur === "object" && valeur !== null) {
      valeur = JSON.stringify(valeur);
    } else if (typeof valeur === "number" && !Number.isInteger(valeur)) {
      valeur = fr(valeur, 2); // un nombre à virgule s'écrit à la française, comme partout dans la page
    }
    morceaux.push(noms[i] + "=" + valeur);
  }
  let texte = morceaux.join(", ");
  if (texte.length > NB_CARACTERES_DETAIL) {
    texte = texte.slice(0, NB_CARACTERES_DETAIL) + "…";
  }
  return texte;
}

/**
 * Résume en mots le bloc « securite » de GET /sante : lecture, supervision, limite de débit, origines autorisées.
 * @param {Object|null} bloc Le bloc « securite », ou null s'il manque.
 * @returns {void}
 */
function afficherSecurite(bloc) {
  vider(el.securite);
  if (!bloc) {
    el.securite.appendChild(creer("li", "", "Protection de ce serveur : information indisponible."));
    return;
  }
  let lecture = "Lecture et prédiction : ouvertes à tous, sans limite de débit.";
  if (bloc.limite_par_minute > 0) {
    lecture = "Lecture et prédiction : ouvertes à tous, protégées par la limite de débit.";
  }
  if (bloc.cle_consultation_active) {
    lecture = "Lecture et prédiction : une clé de consultation est exigée (déploiement privé).";
  }
  let supervision = "Supervision : fermée (aucune clé de supervision valide n'est configurée et l'environnement n'est pas « local »).";
  if (bloc.supervision === "clé exigée") {
    supervision = "Supervision : une clé de supervision est exigée.";
  } else if (bloc.supervision === "ouverte (local)") {
    supervision = "Supervision : ouverte sans clé, parce que l'environnement est « local » ET qu'aucune clé de supervision n'est configurée.";
  } else if (bloc.supervision === "non configurée (clé trop courte)") {
    supervision = "Supervision : fermée (la clé de supervision configurée est trop courte : 16 caractères au minimum).";
  }
  let limite = "Limite de débit : désactivée.";
  if (bloc.limite_par_minute > 0) {
    limite = "Limite de débit : " + bloc.limite_par_minute + " appels par minute et par adresse de client.";
  }
  let origines = "Origines autorisées (CORS) : aucune, aucune autre origine ne peut lire ses réponses.";
  if (bloc.origines_cors && bloc.origines_cors.length > 0) {
    origines = "Origines autorisées (CORS) : " + bloc.origines_cors.join(", ") + ".";
  }
  const lignes = [lecture, supervision, limite, origines, "Environnement : " + bloc.environnement + "."];
  for (let i = 0; i < lignes.length; i++) {
    el.securite.appendChild(creer("li", "", lignes[i]));
  }
}

/**
 * Montre le champ « Clé de consultation » seulement si /sante dit que l'API exige une clé de consultation.
 * @returns {void}
 */
function majChampConsultation() {
  el.blocConsultation.hidden = consultationExigee() !== true;
}

/**
 * Écrit l'erreur dans la zone d'alerte, avec une phrase claire pour 401 (clé absente ou fausse), 503 (supervision fermée)
 * et 429 (limite de débit).
 * @param {Error} erreur L'erreur attrapée.
 * @returns {void}
 */
function afficherErreur(erreur) {
  let message = "Une erreur inattendue s'est produite dans la page.";
  if (erreur instanceof ErreurApi) {
    message = erreur.message;
    if (erreur.statut === 401 && lireCleSupervision() === "") {
      message = "Clé de supervision absente : ce serveur l'exige. Saisissez-la dans le champ « Clé de supervision » puis cliquez sur « Actualiser ». (" + erreur.message + ")";
    } else if (erreur.statut === 401) {
      message = "La clé de supervision saisie est refusée par le serveur (absente ou incorrecte). Vérifiez-la puis cliquez sur « Actualiser ». ";
      if (consultationExigee() === true) {
        message = message + "Ne confondez pas : la clé de consultation ne donne pas accès à la supervision. ";
      }
      message = message + "(" + erreur.message + ")";
    } else if (erreur.statut === 503) {
      message = "La supervision est fermée sur ce serveur : aucune clé de supervision valide n'y est configurée (clé absente ou de moins de 16 caractères), ou l'environnement n'est pas « local ». Elle se configure côté serveur, jamais dans la page. (" + erreur.message + ")";
    }
  }
  el.erreur.textContent = message;
}

/**
 * Remplit les deux tableaux (alertes de la GMAO simulée, journal du serveur), les plus récentes lignes d'abord.
 * @param {Object} alertes La réponse de GET /supervision/alertes.
 * @param {Object} journal La réponse de GET /supervision/journal.
 * @returns {void}
 */
function afficherTableaux(alertes, journal) {
  const lignesAlertes = [];
  for (let i = alertes.alertes.length - 1; i >= 0; i--) {
    const a = alertes.alertes[i];
    lignesAlertes.push([heureCourte(a.horodatage), String(a.moteur), String(a.cycle), String(a.modele), fr(a.rul_predite, 1), fr(a.seuil, 0), String(a.statut)]);
  }
  vider(el.tableAlertes);
  if (lignesAlertes.length === 0) {
    el.tableAlertes.appendChild(creer("p", "vide", "Aucune alerte dans la boîte : une alerte s'écrit quand une RUL prédite est inférieure ou égale au seuil."));
  } else {
    el.tableAlertes.appendChild(creerTableau("Dernières alertes de la boîte de la GMAO simulée", ["Heure", "Moteur", "Cycle", "Modèle", "RUL prédite", "Seuil", "Statut"], lignesAlertes));
  }
  const lignesJournal = [];
  for (let i = journal.evenements.length - 1; i >= 0; i--) {
    const e = journal.evenements[i];
    lignesJournal.push([heureCourte(e.horodatage), String(e.type), detailEvenement(e)]);
  }
  vider(el.tableJournal);
  if (lignesJournal.length === 0) {
    el.tableJournal.appendChild(creer("p", "vide", "Le journal est vide."));
  } else {
    el.tableJournal.appendChild(creerTableau("Derniers événements du journal du serveur", ["Heure", "Type", "Détail"], lignesJournal));
  }
  vider(el.badgeAlertes);
  vider(el.badgeJournal);
  el.badgeAlertes.appendChild(creerBadgeStatut(alertes.statuts[0].statut));
  el.badgeJournal.appendChild(creerBadgeStatut(journal.statuts[0].statut));
  const elements = [];
  for (let i = 0; i < alertes.statuts.length; i++) {
    elements.push(alertes.statuts[i]);
  }
  for (let i = 0; i < journal.statuts.length; i++) {
    elements.push(journal.statuts[i]);
  }
  afficherStatuts(el.statuts, elements);
}

/**
 * Actualise l'onglet : résumé de sécurité, puis alertes et journal, une requête après l'autre. Les clés saisies sont gardées
 * dans sessionStorage ; celle de supervision est envoyée aux seules routes de supervision. Une nouvelle actualisation annule la précédente.
 * @returns {Promise<void>}
 */
export async function actualiserSupervision() {
  poserCleSupervision(el.cle.value.trim());
  poserCleConsultation(el.cleConsultation.value.trim());
  el.erreur.textContent = "";
  if (etat.controleur) {
    etat.controleur.abort();
  }
  etat.controleur = new AbortController();
  etat.generation = etat.generation + 1;
  const generation = etat.generation;
  const signal = etat.controleur.signal;
  const n = Number(el.nombre.value);
  el.chargement.textContent = "Lecture de la supervision…";
  try {
    // le résumé de sécurité vient de /sante ; s'il manque, le reste de l'onglet fonctionne quand même
    let bloc = null;
    try {
      const sante = await lireSante();
      bloc = sante.securite || null;
    } catch (erreur) {
      bloc = null;
    }
    if (generation !== etat.generation) {
      return;
    }
    afficherSecurite(bloc);
    majChampConsultation();
    const alertes = await lireAlertes(n, signal);
    if (generation !== etat.generation) {
      return;
    }
    const journal = await lireJournal(n, signal);
    if (generation !== etat.generation) {
      return;
    }
    afficherTableaux(alertes, journal);
    etat.dejaCharge = true;
    el.chargement.textContent = "";
  } catch (erreur) {
    if (estAnnulation(erreur) || generation !== etat.generation) {
      return;
    }
    el.chargement.textContent = "";
    vider(el.tableAlertes);
    vider(el.tableJournal);
    vider(el.badgeAlertes);
    vider(el.badgeJournal);
    afficherStatuts(el.statuts, []);
    afficherErreur(erreur);
  }
}

/**
 * Appelée à l'ouverture de l'onglet : remplit les tableaux la première fois.
 * @returns {void}
 */
export function ouvrirSupervision() {
  majChampConsultation();
  if (!etat.dejaCharge) {
    actualiserSupervision();
  }
}

/**
 * Branche l'onglet : champ de clé (repris de sessionStorage), « Oublier la clé », nombre de lignes, « Actualiser ».
 * @returns {void}
 */
export function demarrerSupervision() {
  trouverElements();
  el.cle.value = lireCleSupervision();
  el.cleConsultation.value = lireCleConsultation();
  el.actualiser.addEventListener("click", actualiserSupervision);
  el.nombre.addEventListener("change", actualiserSupervision);
  el.cle.addEventListener("change", function () {
    poserCleSupervision(el.cle.value.trim());
  });
  el.cleConsultation.addEventListener("change", function () {
    poserCleConsultation(el.cleConsultation.value.trim());
  });
  el.oublier.addEventListener("click", oublierLesCles);
}

/**
 * « Oublier la clé » : efface les deux clés (champs et sessionStorage), annule l'actualisation en cours (sa réponse, si elle
 * arrive, est ignorée) et vide les tableaux qui avaient été lus avec ces clés.
 * @returns {void}
 */
function oublierLesCles() {
  if (etat.controleur) {
    etat.controleur.abort();
  }
  etat.controleur = null;
  etat.generation = etat.generation + 1;
  etat.dejaCharge = false;
  poserCleSupervision("");
  poserCleConsultation("");
  el.cle.value = "";
  el.cleConsultation.value = "";
  el.erreur.textContent = "";
  vider(el.tableAlertes);
  vider(el.tableJournal);
  vider(el.badgeAlertes);
  vider(el.badgeJournal);
  afficherStatuts(el.statuts, []);
  el.chargement.textContent = "Clés oubliées : elles ne sont plus gardées dans ce navigateur, et les tableaux ont été vidés.";
}
