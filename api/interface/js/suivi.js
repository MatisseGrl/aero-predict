// suivi.js : l'onglet « Suivre un moteur ». Le navigateur REJOUE la vie d'un moteur : à chaque pas il envoie à l'API
// les seules mesures reçues jusqu'au cycle t (jamais les vols futurs, sauf la validation d'un fichier déposé : voir
// `texteGarantie`) et affiche la RUL prédite.
//
// Le fichier est organisé ainsi :
//   1. constantes et état de la page ;
//   2. remise à zéro, chargement du moteur ou du fichier ;
//   3. le rejeu (un calcul à la fois, Lecture, Pause, « Aller au dernier cycle ») ;
//   4. l'affichage, mis à jour SUR PLACE (les éléments ne sont pas reconstruits à chaque cycle : le focus et le
//      <details> ouvert restent où ils sont) ;
//   5. le branchement des commandes (fonction `demarrerSuivi`, appelée par principal.js).

import { creer, vider, fr, frSigne, attendre, creerTableau } from "./outils.js";
import { listerMoteurs, lireMoteurTest, predire, predireFichier, ErreurApi, estAnnulation } from "./appels.js";
import { dessinerCourbes, creerLegendeBascule } from "./graphiques.js";
import { afficherStatuts, creerBadgeAlerte, EXPLICATIONS_ALERTE, STATUT_SIMULE, STATUT_PREENREGISTRE } from "./statuts.js";
import { decouperFichier, construireDemande, classerAlerte, enAlerte, empreinteTexte } from "./pur.js";

// ============================================================================================================
// 1. Constantes et état
// ============================================================================================================

const SOUS_JEUX = ["FD001", "FD002", "FD003", "FD004"];
const CLE_MODELE_RETENU = "lstm"; // l'ensemble de 5 LSTM : le modèle retenu de l'évaluation
const PAUSE_ENTRE_CYCLES_MS = 120; // petit temps de lecture entre deux cycles pendant la lecture automatique
const RUL_PLAFOND = 125; // la RUL est plafonnée à 125 à l'entraînement : échelle minimale du graphique
const PHRASE_GARANTIE_TEST = "Le navigateur n'envoie à l'API que les cycles reçus jusqu'à t : les vols futurs ne quittent jamais la page.";
const PHRASE_GARANTIE_FICHIER = "Fichier déposé : la validation envoie le fichier entier une seule fois (le sous-jeu détecté vient donc du fichier entier). Le rejeu n'envoie ensuite que les cycles reçus jusqu'à t.";

// Modèle mis en avant : trait épais, couleur d'accent. Les autres : traits fins, atténués, un motif de tirets chacun.
const STYLE_MIS_EN_AVANT = { couleur: "#0A5C66", tirets: "", epaisseur: 4 };
const STYLES_AUTRES = [
  { couleur: "#6B4C8A", tirets: "8 4", epaisseur: 1.75 },
  { couleur: "#8A6A2F", tirets: "2 4", epaisseur: 2 },
  { couleur: "#3F6EA8", tirets: "10 3 2 3", epaisseur: 1.75 },
  { couleur: "#5E6B7C", tirets: "4 4", epaisseur: 1.75 },
  { couleur: "#8A3D63", tirets: "14 4", epaisseur: 1.75 },
];
// La vraie RUL se reconnaît sans la couleur : longs tirets, trait plus épais et étiquette « vraie RUL » en bout de courbe.
const STYLE_VERITE = { couleur: "#0E1B2C", tirets: "16 6", epaisseur: 2.5 };
const COULEUR_SEUIL = "#B3261E";

// L'état de la page. « t » est le nombre de lignes reçues par les modèles (0 : aucune).
const etat = {
  source: "test", // "test" ou "fichier"
  moteur: null, // réponse de GET /moteurs-test/{sous_jeu}/{numero}
  fichierChoisi: null, // le File choisi ou déposé (gardé pour revalider si on change un réglage)
  fichierNom: "", // son nom
  fichierEmpreinte: "", // empreinte de son contenu (voir empreinteTexte) : clé de la mémoire des explications
  fichierTrie: false, // vrai si la page a dû remettre ses lignes dans l'ordre des cycles
  entete: "", // ligne d'en-tête d'un CSV, ou ""
  infoSousJeu: null, // {sousJeu, detecte, raison} pour un fichier validé
  statutsListe: null, // statuts renvoyés par la liste des moteurs de test
  sousJeuReel: "FD001", // le sous-jeu envoyé à /predire
  lignes: [], // les lignes rejouables : listes de 26 nombres (moteur de test) ou lignes de texte (fichier)
  numeros: [], // le numéro de cycle de chaque ligne
  verite: null, // la vraie RUL de chaque ligne (moteur de test seulement), sinon null
  t: 0, // nombre de lignes reçues
  resultats: {}, // nombre de lignes reçues -> réponse de /predire (ne dépend ni du seuil : voir `alerteDuModele`)
  dernierNeuf: 0, // le dernier n calculé par un appel à l'API (les autres viennent de la mémoire)
  revele: false, // la vraie RUL est-elle révélée ?
  lecture: false, // un parcours (Lecture ou « Aller au dernier cycle ») est-il en cours ?
  occupe: false, // une requête est-elle en cours ? (jamais deux en parallèle)
  generation: 0, // augmente à chaque remise à zéro : une réponse tardive d'un ancien suivi est ignorée
  boucle: 0, // numéro du parcours en cours : un ancien parcours qui se réveille s'arrête
  jetonListe: 0, // idem pour la liste des moteurs
  controleur: null, // AbortController des requêtes en vol
  controleurListe: null, // AbortController de la liste des moteurs
  pas: 5, // nombre de cycles par pas
  progression: "", // texte « Calcul du cycle X sur N »
  erreur: "", // dernier message d'erreur affiché
  masquees: {}, // courbes masquées par la légende : {identifiant: true}
  signatureLegende: "", // pour ne refaire la légende que si ses entrées changent
};

// Les éléments de la page (remplis par `demarrerSuivi`).
const el = {};

// ============================================================================================================
// 2. Remise à zéro, chargement du moteur ou du fichier
// ============================================================================================================

/**
 * Remet à zéro le suivi (résultats, cycle reçu, révélation, parcours) sans toucher au moteur chargé. Annule la requête
 * en vol (AbortController) ; une réponse qui arriverait quand même est ignorée grâce au numéro de génération.
 * @returns {void}
 */
function remettreAZero() {
  if (etat.controleur) {
    etat.controleur.abort();
  }
  etat.controleur = new AbortController();
  etat.generation = etat.generation + 1;
  etat.boucle = etat.boucle + 1;
  etat.t = 0;
  etat.resultats = {};
  etat.dernierNeuf = 0;
  etat.revele = false;
  etat.lecture = false;
  etat.occupe = false;
  etat.progression = "";
  effacerErreur();
}

/**
 * Lit les réglages courants de la page.
 * @returns {Object} {origineConnue, debut, seuil, sousJeu, numero}.
 */
function lireReglages() {
  return {
    origineConnue: el.modeOrigine.checked,
    debut: Number(el.debut.value),
    seuil: Number(el.seuil.value),
    sousJeu: el.sousJeuTest.value,
    numero: Number(el.numero.value),
  };
}

/**
 * Prépare les lignes à rejouer à partir du moteur de test chargé et du mode choisi :
 * « premier vol connu » rejoue tout depuis le cycle 1 ; « sans origine » rejoue à partir du cycle X choisi.
 * @returns {void}
 */
function preparerLignesTest() {
  const reglages = lireReglages();
  const moteur = etat.moteur;
  const positionCycle = moteur.colonnes.indexOf("time_cycles");
  let premierCycle = 1;
  if (!reglages.origineConnue) {
    premierCycle = reglages.debut;
  }
  etat.lignes = [];
  etat.numeros = [];
  etat.verite = [];
  etat.entete = "";
  for (let i = 0; i < moteur.mesures.length; i++) {
    const cycle = moteur.mesures[i][positionCycle];
    if (cycle >= premierCycle) {
      etat.lignes.push(moteur.mesures[i]);
      etat.numeros.push(cycle);
      etat.verite.push(moteur.rul_vraie_par_cycle[i]);
    }
  }
  etat.sousJeuReel = moteur.sous_jeu;
  remettreAZero();
  rendre();
}

/**
 * Charge le moteur de test choisi (sous-jeu + numéro) depuis l'API, puis prépare le rejeu.
 * @returns {Promise<void>}
 */
async function chargerMoteur() {
  const reglages = lireReglages();
  if (!reglages.numero) {
    return;
  }
  remettreAZero();
  etat.moteur = null;
  etat.lignes = [];
  poserChargement("Chargement du moteur " + reglages.numero + " de " + reglages.sousJeu + "…");
  const generation = etat.generation;
  try {
    const moteur = await lireMoteurTest(reglages.sousJeu, reglages.numero, etat.controleur.signal);
    if (generation !== etat.generation) {
      return;
    }
    etat.moteur = moteur;
    el.debut.max = String(moteur.nb_cycles);
    if (Number(el.debut.value) > moteur.nb_cycles) {
      el.debut.value = String(moteur.nb_cycles);
    }
    majSortieDebut();
    poserChargement("");
    preparerLignesTest();
  } catch (erreur) {
    if (estAnnulation(erreur) || generation !== etat.generation) {
      return;
    }
    poserChargement("");
    afficherErreur(erreur);
    rendre();
  }
}

/**
 * Remplit le menu des moteurs de test d'un sous-jeu (GET /moteurs-test/{sous_jeu}). Une réponse qui n'est plus celle du
 * sous-jeu choisi est ignorée.
 * @param {string} sousJeu "FD001" à "FD004".
 * @returns {Promise<boolean>} Vrai si le menu a été rempli avec CETTE réponse.
 */
async function remplirListeMoteurs(sousJeu) {
  if (etat.controleurListe) {
    etat.controleurListe.abort();
  }
  etat.controleurListe = new AbortController();
  etat.jetonListe = etat.jetonListe + 1;
  const jeton = etat.jetonListe;
  poserChargement("Lecture de la liste des moteurs de " + sousJeu + "…");
  try {
    const reponse = await listerMoteurs(sousJeu, etat.controleurListe.signal);
    if (jeton !== etat.jetonListe || el.sousJeuTest.value !== sousJeu) {
      return false; // le sous-jeu a changé entre-temps : cette liste n'est plus la bonne
    }
    vider(el.numero);
    for (let i = 0; i < reponse.moteurs.length; i++) {
      ajouterOption(el.numero, String(reponse.moteurs[i]), "Moteur " + reponse.moteurs[i]);
    }
    etat.statutsListe = reponse.statuts;
    poserChargement("");
    return true;
  } catch (erreur) {
    if (estAnnulation(erreur) || jeton !== etat.jetonListe) {
      return false;
    }
    poserChargement("");
    vider(el.numero); // la liste de l'ancien sous-jeu ne doit pas rester dans le menu
    afficherErreur(erreur);
    return false;
  }
}

/**
 * Valide un fichier déposé avec POST /predire/fichier (une seule requête qui donne aussi l'estimation au dernier
 * cycle), puis prépare le rejeu cycle par cycle de ses lignes (remises dans l'ordre des cycles).
 * Tout changement de réglage pendant la validation la relance : l'ancienne est annulée et ignorée.
 * @param {File} fichier Le fichier choisi ou déposé.
 * @returns {Promise<void>}
 */
async function chargerFichier(fichier) {
  const reglages = lireReglages();
  remettreAZero();
  etat.fichierChoisi = fichier;
  etat.lignes = [];
  etat.moteur = null;
  rendre();
  poserChargement("Validation du fichier « " + fichier.name + " » (le premier appel charge les modèles)…");
  const generation = etat.generation;
  const signal = etat.controleur.signal;
  try {
    const texte = await fichier.text();
    const decoupe = decouperFichier(texte);
    const empreinte = empreinteTexte(texte); // distingue deux fichiers de même nom et de même longueur
    if (generation !== etat.generation) {
      return;
    }
    const reponse = await predireFichier(fichier, el.sousJeuFichier.value, reglages.origineConnue, reglages.seuil, signal);
    if (generation !== etat.generation) {
      return;
    }
    etat.fichierNom = fichier.name;
    etat.fichierEmpreinte = empreinte;
    etat.fichierTrie = !decoupe.etaitTrie;
    etat.entete = decoupe.entete;
    etat.lignes = decoupe.lignes;
    etat.numeros = decoupe.numeros;
    etat.verite = null;
    etat.sousJeuReel = reponse.sous_jeu;
    etat.infoSousJeu = { sousJeu: reponse.sous_jeu, detecte: reponse.sous_jeu_detecte, raison: reponse.raison_sous_jeu };
    // l'estimation au dernier cycle vient d'être calculée : on la garde et on l'affiche
    etat.resultats[etat.lignes.length] = reponse;
    etat.dernierNeuf = etat.lignes.length;
    etat.t = etat.lignes.length;
    poserChargement("");
    rendre();
  } catch (erreur) {
    if (estAnnulation(erreur) || generation !== etat.generation) {
      return;
    }
    poserChargement("");
    afficherErreur(erreur);
    rendre();
  }
}

// ============================================================================================================
// 3. Le rejeu : un calcul à la fois
// ============================================================================================================

/**
 * Fabrique le corps de la requête POST /predire pour les n premières lignes du suivi (voir `construireDemande`).
 * @param {number} n Le nombre de lignes reçues.
 * @returns {Object} Le corps JSON de la requête.
 */
function demandePour(n) {
  const reglages = lireReglages();
  return construireDemande({
    source: etat.source,
    lignes: etat.lignes,
    entete: etat.entete,
    n: n,
    sousJeu: etat.sousJeuReel,
    origineConnue: reglages.origineConnue,
    seuil: reglages.seuil,
  });
}

/**
 * Dit si le suivi est occupé (une requête part, ou un parcours est en cours) : les commandes sont alors ignorées.
 * @returns {boolean} Vrai si occupé.
 */
function bloque() {
  return etat.occupe || etat.lecture;
}

/**
 * Reçoit les n premières lignes : calcule la prédiction si elle n'est pas déjà en mémoire, puis affiche ce cycle.
 * @param {number} n Le nombre de lignes à recevoir (0 à nombre de lignes).
 * @returns {Promise<boolean>} Vrai si le cycle est affiché ; faux si une erreur ou une annulation s'est produite.
 */
async function allerA(n) {
  const generation = etat.generation;
  effacerErreur();
  if (n === 0) {
    etat.t = 0;
    rendre();
    return true;
  }
  if (!etat.resultats[n]) {
    etat.occupe = true;
    etat.progression = "Calcul du cycle " + etat.numeros[n - 1] + " sur " + etat.numeros[etat.numeros.length - 1] + "…";
    majCommandes();
    try {
      const reponse = await predire(demandePour(n), etat.controleur.signal);
      if (generation !== etat.generation) {
        return false;
      }
      etat.resultats[n] = reponse;
      etat.dernierNeuf = n;
    } catch (erreur) {
      if (generation === etat.generation && !estAnnulation(erreur)) {
        etat.occupe = false;
        afficherErreur(erreur);
        majCommandes();
        annoncer();
      }
      return false;
    }
  }
  etat.occupe = false;
  etat.t = n;
  rendre();
  return true;
}

/**
 * Parcourt le suivi : calcule un cycle après l'autre, une seule requête à la fois, jusqu'au dernier ou jusqu'à Pause.
 * Appelée par « Lecture » (avec une petite pause entre deux cycles) et par « Aller au dernier cycle » (sans pause : tous
 * les pas restants sont calculés d'affilée, la progression est affichée). Si un parcours est en cours, l'appel l'arrête.
 * Chaque parcours a son numéro : un ancien parcours qui se réveille après une Pause puis une nouvelle Lecture s'arrête.
 * @param {boolean} avecPause Vrai pour la lecture automatique, faux pour « Aller au dernier cycle ».
 * @returns {Promise<void>}
 */
async function parcourir(avecPause) {
  if (etat.lecture) {
    etat.lecture = false; // la boucle ci-dessous s'arrête après la requête en cours
    majCommandes();
    return;
  }
  if (etat.occupe) {
    return; // une requête est encore en vol : jamais deux en parallèle
  }
  const total = etat.lignes.length;
  if (total === 0) {
    return;
  }
  if (etat.t >= total) {
    if (!avecPause) {
      return;
    }
    etat.t = 0; // Lecture au bout du moteur : on repart du début
  }
  etat.boucle = etat.boucle + 1;
  const maBoucle = etat.boucle;
  const generation = etat.generation;
  etat.lecture = true;
  majCommandes();
  while (etat.lecture && maBoucle === etat.boucle && generation === etat.generation) {
    const cible = Math.min(etat.t + etat.pas, total);
    const reussi = await allerA(cible);
    if (!reussi || cible >= total) {
      break;
    }
    if (avecPause) {
      await attendre(PAUSE_ENTRE_CYCLES_MS);
    } else {
      await attendre(0); // laisse la page respirer : le bouton Pause reste utilisable
    }
  }
  if (maBoucle === etat.boucle && generation === etat.generation) {
    etat.lecture = false;
    rendre();
    annoncer();
  }
}

// ============================================================================================================
// 4. Affichage (mis à jour sur place)
// ============================================================================================================

/**
 * Écrit le message de chargement (région « status » lue par les lecteurs d'écran). Vide : on l'efface.
 * @param {string} message Le message.
 * @returns {void}
 */
function poserChargement(message) {
  el.chargement.textContent = message;
}

/**
 * Montre une erreur dans la zone d'alerte (toujours présente dans la page, seulement remplie au besoin). Le message
 * vient de l'API (ou « API injoignable ») : posé en texte brut.
 * @param {Error} erreur L'erreur attrapée.
 * @returns {void}
 */
function afficherErreur(erreur) {
  let message = "Une erreur inattendue s'est produite dans la page.";
  if (erreur instanceof ErreurApi) {
    message = erreur.message;
    if (erreur.statut === 429) {
      // limitation de débit : aucun nouvel essai automatique. Pendant une lecture, elle s'arrête (reprise manuelle) ;
      // pour un chargement ou un cycle demandé à la main, on dit seulement d'attendre puis de recommencer l'action.
      if (etat.lecture) {
        message = message + " La lecture est en pause : appuyez sur Lecture pour reprendre.";
      } else {
        message = message + " Attendez ce délai puis recommencez l'action.";
      }
    }
  }
  etat.erreur = message;
  el.erreur.textContent = message;
}

/**
 * Efface la zone d'erreur.
 * @returns {void}
 */
function effacerErreur() {
  etat.erreur = "";
  el.erreur.textContent = "";
}

/**
 * Annonce aux lecteurs d'écran le résultat du cycle courant, ou l'échec du calcul (seulement hors parcours, pour ne
 * pas parler en continu).
 * @returns {void}
 */
function annoncer() {
  if (etat.erreur !== "") {
    el.annonce.textContent = "Le calcul a échoué : " + etat.erreur;
    return;
  }
  const reponse = etat.resultats[etat.t];
  if (!reponse) {
    el.annonce.textContent = "";
    return;
  }
  const cle = cleMisEnAvant(reponse);
  const modele = reponse.modeles[cle];
  let texte = "Cycle " + reponse.cycle_final + " reçu. " + modele.nom + " : RUL prédite " + fr(modele.rul, 1) + " cycles.";
  if (enAlerte(modele.rul, seuilCourant())) {
    texte = texte + " Alerte de maintenance.";
  }
  el.annonce.textContent = texte;
}

/**
 * Le seuil d'alerte choisi dans la page, en cycles.
 * @returns {number} Le seuil.
 */
function seuilCourant() {
  return Number(el.seuil.value);
}

/**
 * Rend un contrôle « désactivé » SANS le désactiver pour de bon : avec l'attribut disabled, le navigateur lui retire le
 * focus clavier à chaque pas. Ici le contrôle garde le focus ; ses gestionnaires ignorent l'activation (voir `bloque`).
 * @param {HTMLElement} controle Le bouton ou le curseur.
 * @param {boolean} desactive Vrai pour le griser.
 * @returns {void}
 */
function poserDesactive(controle, desactive) {
  if (desactive) {
    controle.setAttribute("aria-disabled", "true");
  } else {
    controle.removeAttribute("aria-disabled");
  }
}

/**
 * Dit si un contrôle est grisé par `poserDesactive`.
 * @param {HTMLElement} controle Le contrôle.
 * @returns {boolean} Vrai s'il est grisé.
 */
function estDesactive(controle) {
  return controle.getAttribute("aria-disabled") === "true";
}

/**
 * Met à jour la barre de commandes : libellés, contrôles grisés, curseur du cycle (valeur et texte lu), progression.
 * @returns {void}
 */
function majCommandes() {
  const total = etat.lignes.length;
  el.commandes.hidden = total === 0;
  if (total === 0) {
    return;
  }
  if (etat.lecture) {
    el.lecture.textContent = "Pause";
  } else {
    el.lecture.textContent = "Lecture";
  }
  poserDesactive(el.lecture, etat.occupe && !etat.lecture);
  poserDesactive(el.suivant, bloque() || etat.t >= total);
  poserDesactive(el.dernier, bloque() || etat.t >= total);
  poserDesactive(el.curseurCycle, bloque());
  poserDesactive(el.expliquer, bloque() || etat.t === 0 || !etat.resultats[etat.t]); // il faut un cycle reçu pour l'expliquer
  if (etat.pas === 1) {
    el.suivant.textContent = "Cycle suivant";
  } else {
    el.suivant.textContent = "+" + etat.pas + " cycles";
  }
  el.curseurCycle.max = String(total);
  el.curseurCycle.value = String(etat.t);
  el.curseurCycle.setAttribute("aria-valuetext", texteCurseur(etat.t));
  el.sortieCycle.textContent = libelleCycle();
  el.sortieCycle.hidden = etat.occupe;
  el.etatCalcul.hidden = !etat.occupe;
  if (etat.occupe) {
    el.etatCalcul.textContent = etat.progression;
  }
  if (etat.source === "fichier") {
    el.reveler.hidden = true;
    el.veriteInconnue.hidden = false;
  } else {
    el.veriteInconnue.hidden = true;
    el.reveler.hidden = false;
    if (etat.revele) {
      el.reveler.textContent = "Masquer la vraie RUL";
    } else {
      el.reveler.textContent = "Révéler la vraie RUL";
    }
  }
}

/**
 * Texte lu par les lecteurs d'écran pour la valeur du curseur (« cycle 120 sur 303 »).
 * @param {number} valeur Le nombre de lignes reçues.
 * @returns {string} Le texte.
 */
function texteCurseur(valeur) {
  if (valeur === 0) {
    return "aucun cycle reçu";
  }
  return "cycle " + etat.numeros[valeur - 1] + " sur " + etat.numeros[etat.numeros.length - 1];
}

/**
 * Écrit où en est le suivi : « Cycle 57 reçu (57 sur 192) » ou « Aucun cycle reçu ».
 * @returns {string} Le texte.
 */
function libelleCycle() {
  const total = etat.lignes.length;
  if (etat.t === 0) {
    return "Aucun cycle reçu sur " + total;
  }
  return "Cycle " + etat.numeros[etat.t - 1] + " reçu (" + etat.t + " sur " + total + ")";
}

/**
 * Rend la phrase « mode » plus claire pour la personne qui choisit.
 * @returns {void}
 */
function majAideMode() {
  const reglages = lireReglages();
  if (reglages.origineConnue) {
    el.aideMode.textContent = "Les modèles de l'évaluation répondent, dont l'ensemble de 5 LSTM (modèle retenu). Ils lisent l'âge du moteur : le suivi part du cycle 1.";
  } else {
    el.aideMode.textContent = "Le suivi peut commencer à n'importe quel âge : les modèles « sans origine » ne lisent que les derniers cycles. Un peu moins précis qu'avec le premier vol connu quand le suivi part du cycle 1, mais peu sensibles à un suivi qui commence tard.";
  }
  el.blocDebut.hidden = reglages.origineConnue || etat.source !== "test";
}

/**
 * Met à jour le texte à côté du curseur « le suivi commence au cycle X ».
 * @returns {void}
 */
function majSortieDebut() {
  el.sortieDebut.textContent = "Le suivi commence au cycle " + el.debut.value;
}

/**
 * Met à jour le texte à côté du curseur du seuil d'alerte.
 * @returns {void}
 */
function majSortieSeuil() {
  el.sortieSeuil.textContent = el.seuil.value + " cycles";
}

/**
 * Écrit en français d'où vient l'intervalle d'un modèle et sa couverture MESURÉE sur le test (publiée telle quelle).
 * Mêmes formulations que `texte_source_intervalle` de app/vues/prediction_en_direct.py.
 * @param {Object} intervalle L'intervalle renvoyé par l'API : {bas, haut, nature, niveau_vise, couverture_test}.
 * @returns {string} Par exemple « intervalle à 90 % calibré en validation ; couverture mesurée sur le test : 87 % ».
 */
export function texteSourceIntervalle(intervalle) {
  const couverture = intervalle.couverture_test;
  if (intervalle.nature === "dispersion") {
    if (couverture === null) {
      return "dispersion des 5 réseaux, non calibrée";
    }
    return "dispersion des 5 réseaux, non calibrée ; couverture mesurée : " + fr(100 * couverture, 0) + " %";
  }
  let debut = "intervalle calibré en validation";
  if (intervalle.niveau_vise !== null) {
    debut = "intervalle à " + fr(100 * intervalle.niveau_vise, 0) + " % calibré en validation";
  }
  if (couverture === null) {
    return debut + " ; couverture sur le test non mesurée";
  }
  return debut + " ; couverture mesurée sur le test : " + fr(100 * couverture, 0) + " %";
}

/**
 * Version courte de la source d'un intervalle, pour le tableau compact.
 * @param {Object|null} intervalle L'intervalle renvoyé par l'API, ou null.
 * @returns {string} Par exemple « [102,4 ; 134,2] calibré à 90 %, couverture test 81 % ».
 */
function texteIntervalleCourt(intervalle) {
  if (!intervalle) {
    return "pas d'intervalle";
  }
  let texte = "[" + fr(intervalle.bas, 1) + " ; " + fr(intervalle.haut, 1) + "] ";
  if (intervalle.nature === "dispersion") {
    texte = texte + "dispersion des réseaux, non calibrée";
  } else if (intervalle.niveau_vise !== null) {
    texte = texte + "calibré à " + fr(100 * intervalle.niveau_vise, 0) + " %";
  } else {
    texte = texte + "calibré";
  }
  if (intervalle.couverture_test !== null) {
    texte = texte + ", couverture test " + fr(100 * intervalle.couverture_test, 0) + " %";
  }
  return texte;
}

/**
 * Donne la clé du modèle mis en avant : l'ensemble LSTM s'il existe, sinon le premier modèle de la réponse.
 * @param {Object} reponse La réponse de /predire.
 * @returns {string} La clé.
 */
function cleMisEnAvant(reponse) {
  if (reponse.modeles[CLE_MODELE_RETENU]) {
    return CLE_MODELE_RETENU;
  }
  return Object.keys(reponse.modeles)[0];
}

/**
 * Dresse la liste des clés de modèles dans l'ordre d'affichage : le modèle mis en avant d'abord, puis l'ordre de l'API.
 * @param {Object} reponse La réponse de /predire.
 * @returns {Array<string>} Les clés.
 */
function ordreDesModeles(reponse) {
  const premiere = cleMisEnAvant(reponse);
  const cles = [premiere];
  const toutes = Object.keys(reponse.modeles);
  for (let i = 0; i < toutes.length; i++) {
    if (toutes[i] !== premiere) {
      cles.push(toutes[i]);
    }
  }
  return cles;
}

/**
 * Liste, dans l'ordre croissant, les nombres de lignes reçues (≤ t) dont le résultat est en mémoire.
 * @returns {Array<number>} Les valeurs de n.
 */
function cyclesCalcules() {
  const liste = [];
  const cles = Object.keys(etat.resultats);
  for (let i = 0; i < cles.length; i++) {
    const n = Number(cles[i]);
    if (n <= etat.t) {
      liste.push(n);
    }
  }
  liste.sort(function (a, b) {
    return a - b;
  });
  return liste;
}

/**
 * Met à jour le grand bloc du modèle mis en avant : nom, bandeau d'alerte, RUL en grand, jauge, intervalle et sa source,
 * alerte, vérité après révélation, fiabilité (mode sans origine). Les éléments existent déjà : on change seulement leur texte.
 * L'alerte est recalculée ICI avec le seuil courant (règle de src/alertes.py : RUL prédite <= seuil), sans nouvel appel.
 * @param {Object} reponse La réponse du cycle courant.
 * @returns {void}
 */
function majHero(reponse) {
  const cle = cleMisEnAvant(reponse);
  const modele = reponse.modeles[cle];
  const seuil = seuilCourant();
  el.heroNom.textContent = modele.nom;
  el.heroRetenu.hidden = cle !== CLE_MODELE_RETENU;
  el.heroRul.textContent = fr(modele.rul, 1);
  el.heroCycle.textContent = String(reponse.cycle_final);

  // bandeau : combien de modèles sont en alerte avec le seuil courant
  let enAlerteNombre = 0;
  const cles = Object.keys(reponse.modeles);
  for (let i = 0; i < cles.length; i++) {
    if (enAlerte(reponse.modeles[cles[i]].rul, seuil)) {
      enAlerteNombre = enAlerteNombre + 1;
    }
  }
  if (enAlerteNombre > 0) {
    el.heroBandeau.className = "bandeau bandeau-alerte";
    el.heroBandeau.textContent = "⚠ Alerte maintenance : " + enAlerteNombre + " modèle(s) sur " + cles.length + " prédisent une RUL ≤ " + fr(seuil, 0) + " cycles.";
  } else {
    el.heroBandeau.className = "bandeau bandeau-calme";
    el.heroBandeau.textContent = "Aucune alerte : aucun modèle ne prédit une RUL ≤ " + fr(seuil, 0) + " cycles.";
  }

  // jauge de la RUL : remplissage jusqu'à la RUL, repère du seuil
  el.heroJauge.setAttribute("aria-label", "RUL prédite " + fr(modele.rul, 1) + " cycles sur une échelle de 0 à " + RUL_PLAFOND + " ; seuil d'alerte à " + fr(seuil, 0) + " cycles.");
  el.heroJaugeRemplissage.style.width = Math.min(Math.max(modele.rul / RUL_PLAFOND, 0), 1) * 100 + "%";
  el.heroJaugeRepere.style.left = Math.min(seuil / RUL_PLAFOND, 1) * 100 + "%";
  el.heroJaugeSeuil.textContent = "seuil " + fr(seuil, 0);

  if (modele.intervalle) {
    el.heroIntervalle.textContent = "[" + fr(modele.intervalle.bas, 1) + " ; " + fr(modele.intervalle.haut, 1) + "]";
    el.heroSource.textContent = texteSourceIntervalle(modele.intervalle);
  } else {
    el.heroIntervalle.textContent = "";
    el.heroSource.textContent = "Pas d'intervalle pour ce modèle.";
  }

  if (enAlerte(modele.rul, seuil)) {
    el.heroAlerte.className = "badge-alerte";
    el.heroAlerte.textContent = "⚠ Alerte : RUL prédite ≤ " + fr(seuil, 0) + " cycles";
  } else {
    el.heroAlerte.className = "note";
    el.heroAlerte.textContent = "Pas d'alerte (RUL prédite > " + fr(seuil, 0) + " cycles).";
  }

  // après révélation : vraie RUL, écart, statut d'alerte
  const veriteVisible = etat.revele && etat.verite !== null;
  el.heroVerite.hidden = !veriteVisible;
  if (veriteVisible) {
    const vraie = etat.verite[etat.t - 1];
    const statut = classerAlerte(enAlerte(modele.rul, seuil), vraie, seuil);
    el.heroVraie.textContent = fr(vraie, 1) + " cycles";
    el.heroEcart.textContent = frSigne(modele.rul - vraie, 1) + " cycles";
    vider(el.heroStatut);
    el.heroStatut.appendChild(creerBadgeAlerte(statut));
    el.heroExplication.textContent = EXPLICATIONS_ALERTE[statut];
  }

  // fiabilité (mode sans origine seulement)
  el.fiabilite.hidden = !reponse.fiabilite;
  if (reponse.fiabilite) {
    const f = reponse.fiabilite;
    let mot = "Estimation peu fiable";
    el.fiabilite.className = "fiabilite fiabilite-faible";
    if (f.fiable) {
      mot = "Estimation fiable";
      el.fiabilite.className = "fiabilite fiabilite-bonne";
    }
    el.fiabiliteTitre.textContent = mot;
    el.fiabiliteTexte.textContent = f.nb_vols + " vols observés, au moins " + f.nb_vols_min + " demandés.";
    el.fiabiliteJauge.setAttribute("aria-label", f.nb_vols + " vols observés sur " + f.nb_vols_min + " demandés au minimum : " + mot.toLowerCase() + ".");
    el.fiabiliteRemplissage.style.width = Math.min(f.nb_vols / f.nb_vols_min, 1) * 100 + "%";
    el.fiabiliteRaison.textContent = f.raison;
  }
}

/**
 * Met à jour le tableau compact des autres modèles : modèle, RUL prédite, intervalle et source courte, alerte ; après
 * révélation : vraie RUL, écart, statut d'alerte.
 * @param {Object} reponse La réponse du cycle courant.
 * @returns {void}
 */
function majTableau(reponse) {
  const cles = ordreDesModeles(reponse);
  const seuil = seuilCourant();
  const veriteVisible = etat.revele && etat.verite !== null;
  vider(el.conteneurTableau);
  el.blocTableau.hidden = cles.length < 2;
  el.noteEcart.hidden = !veriteVisible;
  if (cles.length < 2) {
    return;
  }
  const entetes = ["Modèle", "RUL prédite (cycles)", "Intervalle et source", "Alerte"];
  if (veriteVisible) {
    entetes.push("Vraie RUL", "Écart", "Statut d'alerte");
  }
  const lignes = [];
  for (let i = 1; i < cles.length; i++) {
    const modele = reponse.modeles[cles[i]];
    const alerte = enAlerte(modele.rul, seuil);
    let texteAlerte = "Pas d'alerte";
    if (alerte) {
      texteAlerte = "⚠ Alerte";
    }
    const ligne = [modele.nom, fr(modele.rul, 1), texteIntervalleCourt(modele.intervalle), texteAlerte];
    if (veriteVisible) {
      const vraie = etat.verite[etat.t - 1];
      ligne.push(fr(vraie, 1), frSigne(modele.rul - vraie, 1), classerAlerte(alerte, vraie, seuil));
    }
    lignes.push(ligne);
  }
  el.conteneurTableau.appendChild(creerTableau("RUL prédite par les autres modèles au cycle " + reponse.cycle_final, entetes, lignes));
}

/**
 * Met à jour le graphique « RUL prédite selon le cycle », sa légende à boutons bascule et son tableau de données.
 * Seuls le dessin et le contenu du tableau sont remplacés ; la légende n'est refaite que si ses entrées changent,
 * et le <details> garde son état ouvert ou fermé.
 * @param {Object} reponse La réponse du cycle courant (donne l'ordre des modèles).
 * @returns {void}
 */
function majGraphique(reponse) {
  const calcules = cyclesCalcules();
  const cles = ordreDesModeles(reponse);
  const seuil = seuilCourant();
  const veriteVisible = etat.revele && etat.verite !== null;
  const series = [];
  const entetesTableau = ["Cycle"];
  let maximum = RUL_PLAFOND;
  for (let m = 0; m < cles.length; m++) {
    let style = STYLE_MIS_EN_AVANT;
    if (m > 0) {
      style = STYLES_AUTRES[(m - 1) % STYLES_AUTRES.length];
    }
    const points = [];
    for (let i = 0; i < calcules.length; i++) {
      const modele = etat.resultats[calcules[i]].modeles[cles[m]];
      if (modele) {
        points.push({ x: etat.numeros[calcules[i] - 1], y: modele.rul });
        maximum = Math.max(maximum, modele.rul);
      }
    }
    series.push({ id: cles[m], nom: reponse.modeles[cles[m]].nom, couleur: style.couleur, tirets: style.tirets, epaisseur: style.epaisseur, points: points, etiquetteFin: "" });
    entetesTableau.push(reponse.modeles[cles[m]].nom + " (RUL prédite)");
  }

  // bande de l'intervalle du modèle mis en avant (ou, à défaut, du premier modèle qui en a un)
  let cleBande = null;
  for (let m = 0; m < cles.length; m++) {
    if (cleBande === null && reponse.modeles[cles[m]].intervalle) {
      cleBande = cles[m];
    }
  }
  let bande = null;
  if (cleBande !== null) {
    const pointsBande = [];
    for (let i = 0; i < calcules.length; i++) {
      const modele = etat.resultats[calcules[i]].modeles[cleBande];
      if (modele && modele.intervalle) {
        pointsBande.push({ x: etat.numeros[calcules[i] - 1], bas: Math.max(modele.intervalle.bas, 0), haut: modele.intervalle.haut });
        maximum = Math.max(maximum, modele.intervalle.haut);
      }
    }
    bande = { id: "bande", nom: "Intervalle de " + reponse.modeles[cleBande].nom, couleur: STYLE_MIS_EN_AVANT.couleur, points: pointsBande };
    entetesTableau.push("Intervalle bas (" + reponse.modeles[cleBande].nom + ")", "Intervalle haut");
  }

  maximum = Math.ceil(maximum / 25) * 25;

  // vraie RUL : seulement après la révélation. Tracée plafonnée à l'échelle ; le tableau donne les valeurs exactes.
  if (veriteVisible) {
    const pointsVrai = [];
    let plafonnee = false;
    for (let i = 0; i < etat.t; i++) {
      let y = etat.verite[i];
      if (y > maximum) {
        y = maximum;
        plafonnee = true;
      }
      pointsVrai.push({ x: etat.numeros[i], y: y });
    }
    let nomVrai = "Vraie RUL";
    if (plafonnee) {
      nomVrai = "Vraie RUL (tracé plafonné à " + maximum + ")";
    }
    series.push({ id: "verite", nom: nomVrai, couleur: STYLE_VERITE.couleur, tirets: STYLE_VERITE.tirets, epaisseur: STYLE_VERITE.epaisseur, points: pointsVrai, etiquetteFin: "vraie RUL" });
    entetesTableau.push("Vraie RUL");
  }

  // légende : refaite seulement si ses entrées ont changé
  const entrees = [];
  let signature = "";
  for (let i = 0; i < series.length; i++) {
    entrees.push({ id: series[i].id, nom: series[i].nom, couleur: series[i].couleur, tirets: series[i].tirets, epaisseur: series[i].epaisseur, bande: false });
    signature = signature + series[i].id + "|" + series[i].nom + ";";
  }
  if (bande) {
    entrees.push({ id: bande.id, nom: bande.nom, couleur: bande.couleur, bande: true });
    signature = signature + bande.id + "|" + bande.nom + ";";
  }
  if (signature !== etat.signatureLegende) {
    etat.signatureLegende = signature;
    vider(el.legendeCourbes);
    el.legendeCourbes.appendChild(creerLegendeBascule(entrees, etat.masquees, function (identifiant) {
      if (etat.masquees[identifiant]) {
        delete etat.masquees[identifiant];
      } else {
        etat.masquees[identifiant] = true;
      }
      majBoutonsLegende();
      majGraphique(etat.resultats[etat.t]);
    }));
  }

  const premier = etat.numeros[0];
  const dernier = etat.numeros[etat.t - 1];
  let largeur = el.conteneurSvg.clientWidth;
  if (!largeur) {
    largeur = 560;
  }
  let hauteur = 290;
  if (largeur < 520) {
    hauteur = 250;
  }
  const svg = dessinerCourbes({
    titre: "RUL prédite selon le cycle",
    description: "Courbes de la RUL prédite par chaque modèle, du cycle " + premier + " au cycle " + dernier + ", avec le seuil d'alerte à " + fr(seuil, 0) + " cycles. Les mêmes valeurs sont dans le tableau sous le graphique.",
    largeur: largeur,
    hauteur: hauteur,
    series: series,
    bande: bande,
    lignes: [{ nom: "Seuil d'alerte " + fr(seuil, 0), y: seuil, couleur: COULEUR_SEUIL }],
    masquees: etat.masquees,
    xmin: premier,
    xmax: dernier,
    ymax: maximum,
    titreX: "Cycle reçu",
    titreY: "RUL (cycles)",
  });
  vider(el.conteneurSvg);
  el.conteneurSvg.appendChild(svg);

  // tableau équivalent : une ligne par cycle calculé (bande d'intervalle comprise)
  const lignesTableau = [];
  for (let i = 0; i < calcules.length; i++) {
    const ligne = [String(etat.numeros[calcules[i] - 1])];
    for (let m = 0; m < cles.length; m++) {
      const modele = etat.resultats[calcules[i]].modeles[cles[m]];
      if (modele) {
        ligne.push(fr(modele.rul, 1));
      } else {
        ligne.push("—");
      }
    }
    if (bande) {
      const modeleBande = etat.resultats[calcules[i]].modeles[cleBande];
      if (modeleBande && modeleBande.intervalle) {
        ligne.push(fr(modeleBande.intervalle.bas, 1), fr(modeleBande.intervalle.haut, 1));
      } else {
        ligne.push("—", "—");
      }
    }
    if (veriteVisible) {
      ligne.push(fr(etat.verite[calcules[i] - 1], 1));
    }
    lignesTableau.push(ligne);
  }
  vider(el.tableauDonnees);
  el.tableauDonnees.appendChild(creerTableau("RUL prédite par cycle calculé (cycles restants)", entetesTableau, lignesTableau));
}

/**
 * Remet à jour l'état « enfoncé » des boutons de la légende après un clic (sans refaire la légende : le focus reste).
 * @returns {void}
 */
function majBoutonsLegende() {
  const boutons = el.legendeCourbes.querySelectorAll("button");
  const entrees = etat.signatureLegende.split(";");
  for (let i = 0; i < boutons.length; i++) {
    const identifiant = entrees[i].split("|")[0];
    boutons[i].setAttribute("aria-pressed", String(!etat.masquees[identifiant]));
  }
}

/**
 * Rassemble les éléments de la ligne « Statut des éléments montrés » : ce que dit l'API, plus ce que la page ajoute.
 * Pour un moteur de test, l'entrée générique de l'API « mesures du moteur : fourni par un tiers » n'est pas reprise : elle
 * contredirait « mesures et RUL vraie : préenregistré » (les mesures du jeu de test sont lues dans un fichier). Elle reste
 * pour un fichier déposé, dont les mesures viennent bien de l'appelant.
 * @returns {Array<Object>} La liste {noms, statut, source}.
 */
function elementsDeStatut() {
  const elements = [];
  if (etat.moteur) {
    for (let i = 0; i < etat.moteur.statuts.length; i++) {
      elements.push(etat.moteur.statuts[i]);
    }
  }
  if (etat.source === "test" && etat.statutsListe) {
    for (let i = 0; i < etat.statutsListe.length; i++) {
      elements.push(etat.statutsListe[i]);
    }
  }
  const reponse = etat.resultats[etat.t];
  if (reponse) {
    for (let i = 0; i < reponse.statuts.length; i++) {
      if (etat.source === "test" && reponse.statuts[i].noms === "mesures du moteur") {
        continue;
      }
      elements.push(reponse.statuts[i]);
    }
  }
  elements.push({
    noms: "rejeu cycle par cycle", statut: STATUT_SIMULE,
    source: "le navigateur envoie les cycles reçus jusqu'à t, par pas de " + etat.pas + " ; aucun avion réel",
  });
  if (etat.source === "test") {
    elements.push({
      noms: "vraie RUL", statut: STATUT_PREENREGISTRE,
      source: "RUL_" + etat.sousJeuReel + ".txt (jeu de test NASA C-MAPSS), cachée jusqu'à la révélation",
    });
  }
  return elements;
}

/**
 * Met à jour tout l'onglet à partir de l'état. Aucun élément n'est reconstruit sauf le dessin, le contenu des tableaux
 * et la ligne de statuts : le focus clavier et le <details> ouvert restent en place.
 * @returns {void}
 */
function rendre() {
  majCommandes();
  afficherStatuts(el.statuts, elementsDeStatut());

  // phrase vraie pour la source choisie (voir PHRASE_GARANTIE_*)
  if (etat.source === "fichier") {
    el.garantie.textContent = PHRASE_GARANTIE_FICHIER;
  } else {
    el.garantie.textContent = PHRASE_GARANTIE_TEST;
  }

  // résumé de la source (moteur de test ou fichier)
  el.resume.textContent = "";
  if (etat.source === "test" && etat.moteur) {
    el.resume.textContent = "Moteur " + etat.moteur.numero + " du jeu de test " + etat.moteur.sous_jeu + " : " + etat.moteur.nb_cycles + " cycles au total.";
  } else if (etat.source === "fichier" && etat.lignes.length > 0 && etat.infoSousJeu) {
    let detecte = "indiqué";
    if (etat.infoSousJeu.detecte) {
      detecte = "détecté sur le fichier entier";
    }
    let texte = "Fichier « " + etat.fichierNom + " » : " + etat.lignes.length + " cycles. Sous-jeu " + etat.infoSousJeu.sousJeu + " (" + detecte + "). " + etat.infoSousJeu.raison;
    if (etat.fichierTrie) {
      texte = texte + " Les lignes n'étaient pas dans l'ordre des cycles : la page les a triées pour le rejeu.";
    }
    el.resume.textContent = texte;
  }

  if (etat.lignes.length === 0) {
    el.resultatComplet.hidden = true;
    el.vide.hidden = false;
    if (etat.source === "test") {
      el.vide.textContent = "Choisissez un moteur de test pour commencer.";
    } else {
      el.vide.textContent = "Déposez un fichier de mesures d'un seul moteur (format C-MAPSS à espaces, ou CSV avec en-tête) pour commencer.";
    }
    return;
  }
  const reponse = etat.resultats[etat.t];
  if (!reponse) {
    el.resultatComplet.hidden = true;
    el.vide.hidden = false;
    el.vide.textContent = "Aucun cycle reçu pour l'instant. Appuyez sur Lecture : le navigateur enverra les cycles à l'API par pas de " + etat.pas + ".";
    return;
  }
  el.vide.hidden = true;
  el.resultatComplet.hidden = false;
  majHero(reponse);
  majTableau(reponse);
  majGraphique(reponse);

  // avertissements de l'API (sauf la raison de fiabilité, déjà affichée dans le bloc de fiabilité quand l'estimation est peu fiable)
  let raisonFiabilite = "";
  if (reponse.fiabilite && !reponse.fiabilite.fiable) {
    raisonFiabilite = reponse.fiabilite.raison;
  }
  vider(el.listeAvertissements);
  let nombre = 0;
  for (let i = 0; i < reponse.avertissements.length; i++) {
    if (reponse.avertissements[i] !== raisonFiabilite) {
      el.listeAvertissements.appendChild(creer("li", "", reponse.avertissements[i]));
      nombre = nombre + 1;
    }
  }
  if (reponse.message_intervalle !== "") {
    el.listeAvertissements.appendChild(creer("li", "", reponse.message_intervalle));
    nombre = nombre + 1;
  }
  el.blocAvertissements.hidden = nombre === 0;

  // un résultat tiré de la mémoire n'est pas un calcul : on le dit
  if (etat.dernierNeuf === etat.t) {
    el.noteCalcul.textContent = "Calcul des modèles : " + fr(reponse.temps_ms, 1) + " ms pour ce cycle.";
  } else {
    el.noteCalcul.textContent = "Résultat déjà calculé (" + fr(reponse.temps_ms, 1) + " ms au calcul).";
  }
}

// ============================================================================================================
// 5. Branchement des commandes
// ============================================================================================================

/**
 * Récupère les éléments de la page par leur identifiant.
 * @returns {void}
 */
function trouverElements() {
  const ids = {
    sourceTest: "source-test", sourceFichier: "source-fichier", blocTest: "bloc-test", blocFichier: "bloc-fichier",
    sousJeuTest: "sous-jeu-test", numero: "numero-moteur", hasard: "btn-hasard", sousJeuFichier: "sous-jeu-fichier",
    zoneDepot: "zone-depot", champFichier: "champ-fichier", nomFichier: "nom-fichier",
    modeOrigine: "mode-origine", modeSans: "mode-sans", aideMode: "aide-mode", blocDebut: "bloc-debut", debut: "debut-suivi",
    sortieDebut: "sortie-debut", seuil: "seuil-alerte", sortieSeuil: "sortie-seuil",
    chargement: "etat-chargement", erreur: "zone-erreur", resume: "resume-source", commandes: "commandes",
    lecture: "btn-lecture", suivant: "btn-suivant", dernier: "btn-dernier", choixPas: "choix-pas",
    curseurCycle: "curseur-cycle", sortieCycle: "sortie-cycle", etatCalcul: "etat-calcul", reveler: "btn-reveler",
    veriteInconnue: "verite-inconnue", expliquer: "btn-expliquer", vide: "zone-vide", resultatComplet: "resultat-complet", statuts: "statuts-suivi",
    annonce: "annonce-suivi", garantie: "garantie",
    hero: "hero", heroNom: "hero-nom", heroRetenu: "hero-retenu", heroBandeau: "hero-bandeau", heroRul: "hero-rul",
    heroCycle: "hero-cycle", heroJauge: "hero-jauge", heroJaugeRemplissage: "hero-jauge-remplissage",
    heroJaugeRepere: "hero-jauge-repere", heroJaugeSeuil: "hero-jauge-seuil", heroIntervalle: "hero-intervalle",
    heroSource: "hero-source", heroAlerte: "hero-alerte", heroVerite: "hero-verite", heroVraie: "hero-vraie",
    heroEcart: "hero-ecart", heroStatut: "hero-statut", heroExplication: "hero-explication",
    fiabilite: "fiabilite", fiabiliteTitre: "fiabilite-titre", fiabiliteTexte: "fiabilite-texte",
    fiabiliteJauge: "fiabilite-jauge", fiabiliteRemplissage: "fiabilite-remplissage", fiabiliteRaison: "fiabilite-raison",
    legendeCourbes: "legende-courbes", conteneurSvg: "conteneur-svg", tableauDonnees: "tableau-donnees",
    blocTableau: "bloc-tableau-modeles", conteneurTableau: "conteneur-tableau", noteEcart: "note-ecart",
    blocAvertissements: "bloc-avertissements", listeAvertissements: "liste-avertissements", noteCalcul: "note-calcul",
  };
  const noms = Object.keys(ids);
  for (let i = 0; i < noms.length; i++) {
    el[noms[i]] = document.getElementById(ids[noms[i]]);
  }
}

/**
 * Ajoute une option à un menu déroulant.
 * @param {HTMLSelectElement} menu Le menu.
 * @param {string} valeur La valeur de l'option.
 * @param {string} texte Le texte affiché (par défaut, la valeur).
 * @returns {void}
 */
function ajouterOption(menu, valeur, texte) {
  const option = creer("option", "", texte);
  option.value = valeur;
  menu.appendChild(option);
}

/**
 * Remet le champ fichier à vide et efface le nom affiché : rechoisir le même fichier déclenchera de nouveau « change ».
 * @returns {void}
 */
function viderChampFichier() {
  el.champFichier.value = "";
  el.nomFichier.textContent = "Aucun fichier choisi";
  etat.fichierChoisi = null;
}

/**
 * Change de source (moteur de test ou fichier déposé) : montre le bon bloc et remet le suivi à zéro.
 * @returns {void}
 */
function changerSource() {
  if (el.sourceFichier.checked) {
    etat.source = "fichier";
  } else {
    etat.source = "test";
  }
  el.blocTest.hidden = etat.source !== "test";
  el.blocFichier.hidden = etat.source !== "fichier";
  remettreAZero();
  etat.lignes = [];
  etat.moteur = null;
  etat.infoSousJeu = null;
  viderChampFichier();
  majAideMode();
  if (etat.source === "test") {
    chargerMoteur();
  } else {
    rendre();
  }
}

/**
 * Réagit à un changement de mode, de début de suivi ou de sous-jeu du fichier : le suivi repart de zéro (la mémoire des
 * résultats est vidée, car elle dépend du mode). Un moteur de test est reprécalculé localement ; un fichier est revalidé.
 * Le SEUIL n'est pas concerné : voir `changerSeuil`.
 * @returns {void}
 */
function changerReglage() {
  majAideMode();
  majSortieDebut();
  if (etat.source === "test" && etat.moteur) {
    preparerLignesTest();
  } else if (etat.source === "fichier" && etat.fichierChoisi) {
    chargerFichier(etat.fichierChoisi);
  }
}

/**
 * Réagit au curseur du seuil d'alerte : la RUL prédite ne dépend pas du seuil, donc rien n'est recalculé et la mémoire
 * est gardée. Seules les alertes (règle de src/alertes.py : RUL prédite <= seuil) et le trait du seuil sont redessinés.
 * @returns {void}
 */
function changerSeuil() {
  majSortieSeuil();
  if (etat.lignes.length > 0 && etat.resultats[etat.t]) {
    rendre();
  }
}

/**
 * Choisit un moteur de test au hasard dans la liste et le charge.
 * @returns {void}
 */
function tirerAuHasard() {
  const nombre = el.numero.options.length;
  if (nombre === 0) {
    return;
  }
  el.numero.selectedIndex = Math.floor(Math.random() * nombre);
  chargerMoteur();
}

/**
 * Prend en charge un fichier choisi ou déposé.
 * @param {File} fichier Le fichier.
 * @returns {void}
 */
function recevoirFichier(fichier) {
  el.nomFichier.textContent = fichier.name;
  chargerFichier(fichier);
}

/**
 * Branche le glisser-déposer sur la zone de dépôt (le champ fichier reste utilisable au clavier).
 * @returns {void}
 */
function brancherDepot() {
  el.zoneDepot.addEventListener("dragover", function (evenement) {
    evenement.preventDefault();
    el.zoneDepot.classList.add("depot-survol");
  });
  el.zoneDepot.addEventListener("dragleave", function () {
    el.zoneDepot.classList.remove("depot-survol");
  });
  el.zoneDepot.addEventListener("drop", function (evenement) {
    evenement.preventDefault();
    el.zoneDepot.classList.remove("depot-survol");
    if (evenement.dataTransfer.files.length > 0) {
      recevoirFichier(evenement.dataTransfer.files[0]);
    }
  });
  el.champFichier.addEventListener("change", function () {
    if (el.champFichier.files.length > 0) {
      recevoirFichier(el.champFichier.files[0]);
    }
  });
}

/**
 * Branche les commandes de rejeu (Lecture/Pause, pas, curseur, vraie RUL). Les contrôles grisés par `poserDesactive`
 * gardent le focus : leurs gestionnaires ignorent simplement l'activation.
 * @returns {void}
 */
function brancherRejeu() {
  el.lecture.addEventListener("click", function () {
    if (estDesactive(el.lecture)) {
      return;
    }
    parcourir(true);
  });
  el.suivant.addEventListener("click", function () {
    if (estDesactive(el.suivant)) {
      return;
    }
    allerA(Math.min(etat.t + etat.pas, etat.lignes.length)).then(annoncer);
  });
  el.dernier.addEventListener("click", function () {
    if (estDesactive(el.dernier)) {
      return;
    }
    parcourir(false);
  });
  el.choixPas.addEventListener("change", function () {
    etat.pas = Number(el.choixPas.value);
    rendre();
  });
  el.curseurCycle.addEventListener("input", function () {
    if (estDesactive(el.curseurCycle)) {
      el.curseurCycle.value = String(etat.t); // pendant un calcul, le curseur ne bouge pas
      return;
    }
    const valeur = Number(el.curseurCycle.value);
    el.sortieCycle.textContent = texteCurseur(valeur);
    el.curseurCycle.setAttribute("aria-valuetext", texteCurseur(valeur));
  });
  el.curseurCycle.addEventListener("change", function () {
    if (estDesactive(el.curseurCycle)) {
      return;
    }
    allerA(Number(el.curseurCycle.value)).then(annoncer);
  });
  el.reveler.addEventListener("click", function () {
    etat.revele = !etat.revele;
    rendre();
  });
}

/**
 * Décrit le moteur et le cycle courants, pour l'onglet « Expliquer une prédiction ». Le corps de la demande ne contient
 * que les lignes reçues jusqu'au cycle t (même fonction `construireDemande` que le rejeu).
 * @returns {Object|null} {description, sousJeu, cycle, origineConnue, signature, demande} ; null si aucun cycle n'est reçu.
 */
export function lireContexte() {
  if (etat.lignes.length === 0 || etat.t === 0 || !etat.resultats[etat.t]) {
    return null;
  }
  const reglages = lireReglages();
  let description = "";
  let identifiant = "";
  if (etat.source === "test" && etat.moteur) {
    description = "Moteur " + etat.moteur.numero;
    identifiant = "test-" + etat.moteur.numero;
  } else {
    description = "Fichier « " + etat.fichierNom + " »";
    identifiant = "fichier-" + etat.fichierNom + "-" + etat.lignes.length + "-" + etat.fichierEmpreinte;
  }
  const demande = demandePour(etat.t);
  let signature = identifiant + "|" + etat.sousJeuReel + "|" + etat.numeros[etat.t - 1] + "|" + reglages.origineConnue;
  if (!reglages.origineConnue) {
    signature = signature + "|" + etat.numeros[0];
  }
  return {
    description: description,
    sousJeu: etat.sousJeuReel,
    cycle: etat.numeros[etat.t - 1],
    origineConnue: reglages.origineConnue,
    signature: signature,
    demande: demande,
  };
}

/**
 * Démarre l'onglet : trouve les éléments, branche les commandes, charge la liste des moteurs puis le premier moteur.
 * @returns {Promise<void>}
 */
export async function demarrerSuivi() {
  trouverElements();
  for (let i = 0; i < SOUS_JEUX.length; i++) {
    ajouterOption(el.sousJeuTest, SOUS_JEUX[i], SOUS_JEUX[i]);
    ajouterOption(el.sousJeuFichier, SOUS_JEUX[i], SOUS_JEUX[i]);
  }
  remettreAZero();
  majAideMode();
  majSortieSeuil();
  majSortieDebut();

  el.sourceTest.addEventListener("change", changerSource);
  el.sourceFichier.addEventListener("change", changerSource);
  el.sousJeuTest.addEventListener("change", async function () {
    remettreAZero();
    etat.lignes = [];
    etat.moteur = null;
    rendre();
    const rempli = await remplirListeMoteurs(el.sousJeuTest.value);
    if (rempli) {
      chargerMoteur();
    }
  });
  el.numero.addEventListener("change", chargerMoteur);
  el.hasard.addEventListener("click", tirerAuHasard);
  el.sousJeuFichier.addEventListener("change", changerReglage);
  el.modeOrigine.addEventListener("change", changerReglage);
  el.modeSans.addEventListener("change", changerReglage);
  el.debut.addEventListener("input", majSortieDebut);
  el.debut.addEventListener("change", changerReglage);
  el.seuil.addEventListener("input", changerSeuil);
  brancherDepot();
  brancherRejeu();

  let minuterie = null;
  window.addEventListener("resize", function () {
    clearTimeout(minuterie);
    minuterie = setTimeout(function () {
      if (etat.resultats[etat.t]) {
        majGraphique(etat.resultats[etat.t]);
      }
    }, 150); // le graphique reprend la largeur disponible
  });

  const rempli = await remplirListeMoteurs("FD001");
  if (rempli && el.numero.options.length > 0) {
    el.numero.value = el.numero.options[0].value;
  }
  await chargerMoteur();
}
