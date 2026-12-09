// appels.js : TOUS les appels à l'API passent par ce module (un seul endroit à relire pour savoir ce que la page envoie).

// Les adresses de l'API utilisées par la page. Les morceaux entre accolades sont remplacés par `remplir`.
// Un test (tests/test_interface.py) vérifie que chacune de ces adresses existe vraiment dans l'application FastAPI.
export const ADRESSES = {
  sante: "/sante",
  modeles: "/modeles",
  predire: "/predire",
  predireFichier: "/predire/fichier",
  expliquer: "/expliquer",
  importance: "/explicabilite/importance/{sous_jeu}",
  listeMoteurs: "/moteurs-test/{sous_jeu}",
  moteurTest: "/moteurs-test/{sous_jeu}/{numero}",
};

// Phrase affichée quand le serveur ne répond pas du tout (coupure, serveur arrêté).
export const MESSAGE_INJOIGNABLE = "API injoignable : le serveur ne répond pas. Vérifiez qu'il est lancé, puis réessayez.";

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
 * Lit le message d'une réponse d'erreur de l'API (champ « detail »).
 * @param {Response} reponse La réponse HTTP en erreur.
 * @returns {Promise<string>} Le message à montrer.
 */
async function lireMessageErreur(reponse) {
  let message = "Erreur " + reponse.status + " : l'API a refusé la demande.";
  try {
    const corps = await reponse.json();
    if (typeof corps.detail === "string") {
      message = corps.detail;
    }
  } catch (erreur) {
    // corps absent ou illisible : on garde la phrase générique ci-dessus
  }
  return message;
}

/**
 * Appelle une adresse de l'API et renvoie le JSON de la réponse.
 * @param {string} adresse L'adresse complète (déjà remplie).
 * @param {Object} [options] Les options de fetch (méthode, corps...).
 * @returns {Promise<Object>} Le JSON de la réponse.
 * @throws {ErreurApi} Avec un message en français : refus de l'API (422, 503...) ou serveur injoignable (statut 0).
 */
async function appeler(adresse, options) {
  let reponse = null;
  try {
    reponse = await fetch(adresse, options);
  } catch (erreur) {
    if (estAnnulation(erreur)) {
      throw erreur; // annulée par la page (changement de moteur, de mode...) : l'appelant l'ignore
    }
    throw new ErreurApi(MESSAGE_INJOIGNABLE, 0);
  }
  if (!reponse.ok) {
    throw new ErreurApi(await lireMessageErreur(reponse), reponse.status);
  }
  return reponse.json();
}

/**
 * Lit l'état du service (GET /sante).
 * @returns {Promise<Object>} {statut, commit, modeles, remarques...}.
 */
export function lireSante() {
  return appeler(ADRESSES.sante);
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
