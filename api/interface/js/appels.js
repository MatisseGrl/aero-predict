// appels.js : TOUS les appels à l'API passent par ce module (un seul endroit à relire pour savoir ce que la page envoie).
//
// L'adresse de l'API est configurable (fichier config.json, lu au démarrage par `chargerConfig`) : vide, la page appelle le
// serveur qui la sert (démonstration locale) ; sinon (interface sur Vercel), toutes les adresses sont préfixées par celle
// de l'API (Azure). Une adresse INVALIDE (ou un config.json illisible) bloque tous les appels : rien ne part, aucune clé.
// Aucune clé n'est écrite dans ce code : les clés saisies par la personne restent dans sessionStorage.
// Il y a DEUX clés distinctes : la clé de supervision (routes /supervision/... seulement) et la clé de consultation
// (routes de lecture et de prédiction, seulement si l'API dit qu'elle l'exige ; jamais /sante). Voir `choisirCleEnvoyee`.

import { adresseComplete, validerAdresseApi, choisirCleEnvoyee } from "./pur.js";

// Les adresses de l'API utilisées par la page. Les morceaux entre accolades sont remplacés par `remplir`.
// Un test (tests/test_interface.py) vérifie que chacune de ces adresses existe vraiment dans l'application FastAPI.
export const ADRESSES = {
  sante: "/sante",
  modeles: "/modeles",
  predire: "/predire",
  predireFichier: "/predire/fichier",
  expliquer: "/expliquer",
  importance: "/explicabilite/importance/{sous_jeu}",
  supervisionAlertes: "/supervision/alertes",
  supervisionJournal: "/supervision/journal",
  listeMoteurs: "/moteurs-test/{sous_jeu}",
  moteurTest: "/moteurs-test/{sous_jeu}/{numero}",
  historique: "/historique",
  historiqueMoteur: "/historique/{id_moteur}",
};

// Phrase affichée quand le serveur ne répond pas du tout (coupure, serveur arrêté).
export const MESSAGE_INJOIGNABLE = "API injoignable : le serveur ne répond pas. Vérifiez qu'il est lancé, puis réessayez.";

// Adresse de base de l'API : "" = le serveur qui sert la page (cas local). Posée par `chargerConfig`.
let baseApi = "";

// L'adresse de config.json est-elle valide ? Sinon AUCUN appel n'est envoyé (voir `appeler`).
let adresseValide = true;
let raisonConfig = "";

// Phrase affichée quand la configuration de l'adresse est invalide.
export const MESSAGE_CONFIG_INVALIDE = "Configuration de l'adresse de l'API invalide : aucun appel n'est envoyé. Corrigez config.json.";

// Nom de l'en-tête de clé et des entrées de sessionStorage (les clés ne vivent que dans l'onglet du navigateur).
const ENTETE_CLE = "X-API-Key";
const ENTREE_CLE_SUPERVISION = "aero_predict_cle_supervision";
const ENTREE_CLE_CONSULTATION = "aero_predict_cle_consultation";

// Le serveur exige-t-il une clé de consultation ? true / false d'après le bloc « securite » de /sante ; null tant que /sante n'a pas répondu.
let consultationActive = null;

/**
 * Lit config.json (même dossier que la page) et valide l'adresse de l'API. Seul un fichier ABSENT (404) vaut « même serveur ».
 * Un fichier présent mais illisible, ou une adresse refusée par `validerAdresseApi`, rend la configuration invalide : la page
 * n'envoie alors aucun appel et aucune clé.
 * @returns {Promise<boolean>} Vrai si la configuration est utilisable.
 */
export async function chargerConfig() {
  baseApi = "";
  adresseValide = true;
  raisonConfig = "";
  let reponse = null;
  try {
    reponse = await fetch("config.json", { cache: "no-store" });
  } catch (erreur) {
    adresseValide = false;
    raisonConfig = "config.json n'a pas pu être lu.";
    return false;
  }
  if (reponse.status === 404) {
    return true; // pas de fichier : même serveur que la page (démonstration locale)
  }
  if (!reponse.ok) {
    adresseValide = false;
    raisonConfig = "config.json répond une erreur " + reponse.status + ".";
    return false;
  }
  let config = null;
  try {
    config = await reponse.json();
  } catch (erreur) {
    adresseValide = false;
    raisonConfig = "config.json n'est pas un JSON valide.";
    return false;
  }
  const verdict = validerAdresseApi(config && config.adresse_api);
  if (!verdict.valide) {
    adresseValide = false;
    raisonConfig = verdict.raison;
    return false;
  }
  baseApi = verdict.base;
  return true;
}

/**
 * Dit si l'adresse de l'API (config.json) est utilisable.
 * @returns {boolean} Faux : aucun appel ne part.
 */
export function configValide() {
  return adresseValide;
}

/**
 * Donne la raison pour laquelle la configuration est invalide.
 * @returns {string} Le texte, ou "".
 */
export function raisonConfigInvalide() {
  return raisonConfig;
}

/**
 * Donne l'adresse de base de l'API retenue au démarrage.
 * @returns {string} L'adresse ("" : même serveur).
 */
export function adresseApi() {
  return baseApi;
}

/**
 * Dit si le serveur exige une clé de consultation (d'après /sante).
 * @returns {boolean|null} true, false, ou null si /sante n'a pas encore répondu.
 */
export function consultationExigee() {
  return consultationActive;
}

/**
 * Lit une clé gardée dans sessionStorage (elle disparaît à la fermeture de l'onglet).
 * @param {string} entree Le nom de l'entrée.
 * @returns {string} La clé, ou "".
 */
function lireEntree(entree) {
  try {
    return window.sessionStorage.getItem(entree) || "";
  } catch (erreur) {
    return ""; // stockage indisponible (navigation privée stricte) : pas de clé
  }
}

/**
 * Garde une clé dans sessionStorage seulement (pas de stockage durable, jamais un fichier).
 * @param {string} entree Le nom de l'entrée.
 * @param {string} cle La clé saisie (vide : l'entrée est supprimée).
 * @returns {void}
 */
function poserEntree(entree, cle) {
  try {
    if (cle === "") {
      window.sessionStorage.removeItem(entree);
    } else {
      window.sessionStorage.setItem(entree, cle);
    }
  } catch (erreur) {
    // stockage indisponible : la clé ne sera pas retenue
  }
}

/** Lit la clé de supervision saisie. @returns {string} La clé, ou "". */
export function lireCleSupervision() {
  return lireEntree(ENTREE_CLE_SUPERVISION);
}

/** Garde la clé de supervision saisie (vide : l'oublie). @param {string} cle La clé. @returns {void} */
export function poserCleSupervision(cle) {
  poserEntree(ENTREE_CLE_SUPERVISION, cle);
}

/** Lit la clé de consultation saisie. @returns {string} La clé, ou "". */
export function lireCleConsultation() {
  return lireEntree(ENTREE_CLE_CONSULTATION);
}

/** Garde la clé de consultation saisie (vide : l'oublie). @param {string} cle La clé. @returns {void} */
export function poserCleConsultation(cle) {
  poserEntree(ENTREE_CLE_CONSULTATION, cle);
}

/**
 * Erreur d'un appel à l'API : porte le message en français à montrer tel quel à la personne.
 */
export class ErreurApi extends Error {
  /**
   * @param {string} message Le message en français.
   * @param {number} statut Le code HTTP (422, 503...), ou 0 si le serveur est injoignable.
   */
  constructor(message, statut) {
    super(message);
    this.statut = statut;
    this.retryApresS = 0; // pour un 429 : délai conseillé avant de réessayer, en secondes
  }
}

/**
 * Remplit une adresse à trous avec des valeurs (« /moteurs-test/{sous_jeu}/{numero} » -> « /moteurs-test/FD001/3 »).
 * @param {string} modele L'adresse de l'objet ADRESSES.
 * @param {Object} valeurs Les valeurs à mettre, par exemple {sous_jeu: "FD001", numero: 3}.
 * @returns {string} L'adresse complète (valeurs encodées pour une adresse web).
 */
export function remplir(modele, valeurs) {
  let adresse = modele;
  const noms = Object.keys(valeurs);
  for (let i = 0; i < noms.length; i++) {
    adresse = adresse.replace("{" + noms[i] + "}", encodeURIComponent(String(valeurs[noms[i]])));
  }
  return adresse;
}

/**
 * Dit si une erreur vient d'une requête annulée volontairement (AbortController) : ce n'est pas une panne.
 * @param {Error} erreur L'erreur attrapée.
 * @returns {boolean} Vrai si la requête a été annulée par la page.
 */
export function estAnnulation(erreur) {
  return erreur !== null && erreur !== undefined && erreur.name === "AbortError";
}

/**
 * Fabrique l'erreur d'une réponse en échec : le message de l'API, mais avec des phrases claires pour un 429 (limitation de
 * débit : délai lu dans « retry_apres_s ») et pour un 401 sur une route de lecture (clé de consultation exigée).
 * @param {Response} reponse La réponse HTTP en erreur.
 * @param {boolean} avecCle Vrai si la route est une route de supervision.
 * @returns {Promise<ErreurApi>} L'erreur à lancer.
 */
async function fabriquerErreur(reponse, avecCle) {
  let message = "Erreur " + reponse.status + " : l'API a refusé la demande.";
  let retry = 0;
  try {
    const corps = await reponse.json();
    if (typeof corps.detail === "string") {
      message = corps.detail;
    }
    if (typeof corps.retry_apres_s === "number") {
      retry = corps.retry_apres_s;
    }
  } catch (erreur) {
    // corps absent ou illisible : on garde la phrase générique ci-dessus
  }
  if (reponse.status === 429) {
    if (retry < 1) {
      retry = Number(reponse.headers.get("Retry-After")) || 1;
    }
    const limite = new ErreurApi("Trop de requêtes : reprise possible dans " + retry + " s.", 429);
    limite.retryApresS = retry;
    return limite;
  }
  if (reponse.status === 401 && !avecCle) {
    return new ErreurApi("L'API exige une clé de consultation (erreur 401). Saisissez-la dans l'onglet Supervision (champ « Clé de consultation »), puis recommencez.", 401);
  }
  return new ErreurApi(message, reponse.status);
}

/**
 * Appelle une adresse de l'API et renvoie le JSON de la réponse. L'adresse est préfixée par la base de config.json. La clé
 * saisie est envoyée (en-tête X-API-Key) aux routes de supervision, et aux autres routes seulement si l'API a déjà exigé
 * une clé de consultation.
 * @param {string} adresse Le chemin complet (déjà rempli), par exemple « /sante ».
 * @param {Object} [options] Les options de fetch (méthode, corps...).
 * @param {boolean} [avecCle] Vrai pour une route de supervision.
 * @returns {Promise<Object>} Le JSON de la réponse.
 * @throws {ErreurApi} Avec un message en français : refus de l'API (422, 503...), limitation de débit (429) ou serveur injoignable (statut 0).
 */
async function appeler(adresse, options, avecCle) {
  // configuration invalide : AUCUN appel, aucune clé
  if (!adresseValide) {
    throw new ErreurApi(MESSAGE_CONFIG_INVALIDE + " (" + raisonConfig + ")", 0);
  }
  const reglages = Object.assign({}, options);
  reglages.headers = Object.assign({}, reglages.headers);
  // la clé à envoyer (supervision, consultation ou aucune) est décidée par une fonction pure testée sous Node
  const cle = choisirCleEnvoyee({
    chemin: adresse,
    adresseValide: adresseValide,
    cleSupervision: lireCleSupervision(),
    cleConsultation: lireCleConsultation(),
    consultationActive: consultationActive,
  });
  if (cle !== "") {
    reglages.headers[ENTETE_CLE] = cle;
  }
  let reponse = null;
  try {
    reponse = await fetch(adresseComplete(baseApi, adresse), reglages);
  } catch (erreur) {
    if (estAnnulation(erreur)) {
      throw erreur; // annulée par la page (changement de moteur, de mode...) : l'appelant l'ignore
    }
    throw new ErreurApi(MESSAGE_INJOIGNABLE, 0);
  }
  if (!reponse.ok) {
    throw await fabriquerErreur(reponse, Boolean(avecCle));
  }
  return reponse.json();
}

/**
 * Lit l'état du service (GET /sante).
 * @returns {Promise<Object>} {statut, commit, modeles, remarques...}.
 */
export async function lireSante() {
  const sante = await appeler(ADRESSES.sante);
  // le drapeau « clé de consultation exigée » vient de /sante, lu au chargement : plus de 401 à chaque rechargement
  consultationActive = Boolean(sante.securite && sante.securite.cle_consultation_active);
  return sante;
}

/**
 * Lit les modèles disponibles et leurs chiffres de test (GET /modeles).
 * @returns {Promise<Object>} La réponse de /modeles.
 */
export function lireModeles() {
  return appeler(ADRESSES.modeles);
}

/**
 * Liste les numéros des moteurs de test d'un sous-jeu (GET /moteurs-test/{sous_jeu}).
 * @param {string} sousJeu "FD001" à "FD004".
 * @param {AbortSignal} [signal] Pour annuler la requête.
 * @returns {Promise<Object>} {sous_jeu, moteurs, statuts}.
 */
export function listerMoteurs(sousJeu, signal) {
  return appeler(remplir(ADRESSES.listeMoteurs, { sous_jeu: sousJeu }), { signal: signal });
}

/**
 * Lit les mesures d'un moteur de test, avec la vraie RUL de chaque cycle (GET /moteurs-test/{sous_jeu}/{numero}).
 * @param {string} sousJeu "FD001" à "FD004".
 * @param {number} numero Le numéro du moteur.
 * @param {AbortSignal} [signal] Pour annuler la requête.
 * @returns {Promise<Object>} {mesures, rul_vraie_par_cycle, statuts...}.
 */
export function lireMoteurTest(sousJeu, numero, signal) {
  return appeler(remplir(ADRESSES.moteurTest, { sous_jeu: sousJeu, numero: numero }), { signal: signal });
}

/**
 * Estime la RUL à partir des mesures reçues jusqu'ici (POST /predire).
 * @param {Object} demande Le corps JSON : {sous_jeu, origine_connue, seuil_alerte} plus « mesures » (lignes) OU « texte ».
 * @param {AbortSignal} [signal] Pour annuler la requête.
 * @returns {Promise<Object>} La réponse de /predire.
 */
export function predire(demande, signal) {
  return appeler(ADRESSES.predire, {
    signal: signal,
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(demande),
  });
}

/**
 * Valide un fichier déposé et estime la RUL à son dernier cycle (POST /predire/fichier).
 * @param {File} fichier Le fichier choisi par la personne.
 * @param {string} sousJeu "FD001" à "FD004" ou "auto".
 * @param {boolean} origineConnue Vrai si le fichier part du cycle 1.
 * @param {number} seuilAlerte Le seuil d'alerte, en cycles.
 * @param {AbortSignal} [signal] Pour annuler la requête.
 * @returns {Promise<Object>} La réponse de /predire/fichier.
 */
export function predireFichier(fichier, sousJeu, origineConnue, seuilAlerte, signal) {
  const formulaire = new FormData();
  formulaire.append("fichier", fichier);
  formulaire.append("sous_jeu", sousJeu);
  formulaire.append("origine_connue", String(origineConnue));
  formulaire.append("seuil_alerte", String(seuilAlerte));
  return appeler(ADRESSES.predireFichier, { method: "POST", body: formulaire, signal: signal });
}

/**
 * Demande l'explication d'une prédiction (POST /expliquer) : contributions des capteurs au dernier cycle reçu.
 * @param {Object} demande Le corps JSON de /predire plus « modele » (une clé) et « nb_variables ».
 * @param {AbortSignal} [signal] Pour annuler la requête.
 * @returns {Promise<Object>} La réponse de /expliquer.
 */
export function expliquer(demande, signal) {
  return appeler(ADRESSES.expliquer, {
    signal: signal,
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(demande),
  });
}

/**
 * Lit le classement global archivé des variables d'un sous-jeu (GET /explicabilite/importance/{sous_jeu}).
 * @param {string} sousJeu "FD001" à "FD004".
 * @param {AbortSignal} [signal] Pour annuler la requête.
 * @returns {Promise<Object>} La réponse de la route d'importance.
 */
export function lireImportance(sousJeu, signal) {
  return appeler(remplir(ADRESSES.importance, { sous_jeu: sousJeu }), { signal: signal });
}

/**
 * Lit les dernières alertes de la boîte de la GMAO simulée (GET /supervision/alertes). Envoie la clé saisie.
 * @param {number} n Nombre de lignes voulues.
 * @param {AbortSignal} [signal] Pour annuler la requête.
 * @returns {Promise<Object>} {alertes, statuts...}.
 */
export function lireAlertes(n, signal) {
  return appeler(ADRESSES.supervisionAlertes + "?n=" + encodeURIComponent(String(n)), { signal: signal, cache: "no-store" }, true);
}

/**
 * Lit les derniers événements du journal du serveur (GET /supervision/journal). Envoie la clé saisie.
 * @param {number} n Nombre de lignes voulues.
 * @param {AbortSignal} [signal] Pour annuler la requête.
 * @returns {Promise<Object>} {evenements, statuts...}.
 */
export function lireJournal(n, signal) {
  return appeler(ADRESSES.supervisionJournal + "?n=" + encodeURIComponent(String(n)), { signal: signal, cache: "no-store" }, true);
}

/**
 * Liste les moteurs enregistrés en base, le plus récemment actif d'abord (GET /historique). Envoie la clé de consultation si le serveur l'exige.
 * @param {number} limite Nombre maximal de moteurs voulus (1 à 100).
 * @param {AbortSignal} [signal] Pour annuler la requête.
 * @returns {Promise<Object>} {moteurs, nb_total, base, statuts}.
 */
export function listerHistorique(limite, signal) {
  return appeler(ADRESSES.historique + "?limite=" + encodeURIComponent(String(limite)), { signal: signal, cache: "no-store" });
}

/**
 * Lit l'historique d'un moteur enregistré : ses prédictions par cycle et par modèle, ses alertes (GET /historique/{id_moteur}).
 * @param {number} idMoteur L'identifiant du moteur en base (champ « id_moteur » de la réponse de /predire).
 * @param {number} limite Nombre maximal de CYCLES renvoyés par page.
 * @param {number} depuisCycle Premier cycle renvoyé (1 pour commencer ; ensuite « cycle_suivant » de la page précédente).
 * @param {AbortSignal} [signal] Pour annuler la requête.
 * @returns {Promise<Object>} {moteur, nb_lectures, predictions, alertes, cycle_suivant, statuts...}.
 */
export function lireHistorique(idMoteur, limite, depuisCycle, signal) {
  const adresse = remplir(ADRESSES.historiqueMoteur, { id_moteur: idMoteur }) +
    "?limite=" + encodeURIComponent(String(limite)) + "&depuis_cycle=" + encodeURIComponent(String(depuisCycle));
  return appeler(adresse, { signal: signal, cache: "no-store" });
}
