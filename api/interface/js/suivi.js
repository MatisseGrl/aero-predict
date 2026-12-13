// suivi.js : l'onglet « Diagnostic ». Le navigateur REJOUE la vie d'un moteur : à chaque pas il envoie à l'API les seules
// mesures reçues jusqu'au cycle t (jamais les vols futurs, sauf la validation d'un fichier déposé : voir
// `PHRASE_GARANTIE_FICHIER`) et affiche la RUL prédite.
//
// Le fichier est organisé ainsi :
//   1. constantes et état de la page ;
//   2. remise à zéro, accueil, chargement du moteur ou du fichier ;
//   3. le rejeu (un calcul à la fois, Lecture, Pause, « Aller au dernier cycle ») et l'enregistrement en base ;
//   4. l'affichage, mis à jour SUR PLACE (les éléments ne sont pas reconstruits à chaque cycle : le focus et le
//      <details> ouvert restent où ils sont) ;
//   5. le branchement des commandes (fonction `demarrerSuivi`, appelée par principal.js).

import { creer, vider, ajouter, fr, frSigne, attendre, creerTableau, creerDefile, etiqueterCellules } from "./outils.js";
import { listerMoteurs, lireMoteurTest, predire, predireFichier, ErreurApi, estAnnulation } from "./appels.js";
import { dessinerCourbes, creerLegendeBascule, creerRuban, mettreAJourRuban } from "./graphiques.js";
import { afficherStatuts, creerBadgeAlerte, EXPLICATIONS_ALERTE, STATUT_REEL, STATUT_SIMULE, STATUT_PREENREGISTRE } from "./statuts.js";
import {
  decouperFichier, construireDemande, construireSuivi, raisonNonEnregistre, analyserAvertissements, familleDuModele, familleDuNom, phraseModelesEnAlerte,
  classerAlerte, enAlerte, empreinteTexte, CLE_MODELE_RETENU, RUL_PLAFOND, phrasePlafond, retenuActeSur,
} from "./pur.js";

// ============================================================================================================
// 1. Constantes et état
// ============================================================================================================

// Les quatre sous-jeux C-MAPSS et leur description (nombre de régimes de vol et de modes de panne du jeu de données).
const SOUS_JEUX = [
  { nom: "FD001", description: "1 régime de vol, 1 mode de panne" },
  { nom: "FD002", description: "6 régimes de vol, 1 mode de panne" },
  { nom: "FD003", description: "1 régime de vol, 2 modes de panne" },
  { nom: "FD004", description: "6 régimes de vol, 2 modes de panne" },
];
const PAUSE_ENTRE_CYCLES_MS = 120; // petit temps de lecture entre deux cycles pendant la lecture automatique
const PHRASE_GARANTIE_TEST = "Le navigateur n'envoie à l'API que les cycles reçus jusqu'à t : les vols futurs ne quittent jamais la page.";
const PHRASE_GARANTIE_FICHIER = "Fichier déposé : la validation envoie le fichier entier une seule fois (le sous-jeu détecté vient donc du fichier entier). Le rejeu n'envoie ensuite que les cycles reçus jusqu'à t.";
const PHRASE_BASE_TEST = "Les prédictions et les alertes de ce moteur de test sont gardées dans la base SQLite du serveur, puis consultables dans l'onglet Historique.";
const PHRASE_BASE_FICHIER = "Un fichier enregistré laisse sur le serveur ses mesures, les prédictions et les alertes. L'onglet Historique montre les prédictions à toute personne autorisée à consulter ; les mesures brutes ne sont lisibles que par le rôle supervision. Tout reste là tant que l'exploitant ne vide pas la base (une démonstration en ligne la vide à chaque redémarrage).";

// Styles des courbes : les couleurs sont des jetons de style.css (var(--...)), jamais une couleur écrite ici.
// Modèle retenu : trait épais bleu balisage. Les autres : traits fins, un motif de tirets ET une couleur chacun.
const STYLE_MIS_EN_AVANT = { couleur: "var(--accent)", tirets: "", epaisseur: 4 };
const STYLES_AUTRES = [
  { couleur: "var(--courbe-1)", tirets: "8 4", epaisseur: 1.75 },
  { couleur: "var(--courbe-2)", tirets: "2 4", epaisseur: 2 },
  { couleur: "var(--courbe-3)", tirets: "10 3 2 3", epaisseur: 1.75 },
  { couleur: "var(--courbe-4)", tirets: "4 4", epaisseur: 1.75 },
  { couleur: "var(--courbe-5)", tirets: "14 4", epaisseur: 1.75 },
];
// La vraie RUL se reconnaît sans la couleur : longs tirets, trait plus épais et étiquette « vraie RUL » en bout de courbe.
const STYLE_VERITE = { couleur: "var(--encre)", tirets: "16 6", epaisseur: 2.5 };
const COULEUR_SEUIL = "var(--alerte)";

// L'état de la page. « t » est le nombre de lignes reçues par les modèles (0 : aucune).
const etat = {
  source: "test", // "test" ou "fichier" : d'où viennent les mesures du moteur chargé
  sousJeuChoisi: "FD001", // le segment choisi dans l'accueil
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
  resultats: {}, // nombre de lignes reçues -> réponse de /predire (ne dépend pas du seuil : voir `enAlerte`)
  infosBase: {}, // nombre de lignes reçues -> {enregistre, idMoteur, raison} : ce que la base a vraiment fait pour ce cycle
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
  moteurVisible: false, // la vue « moteur » (et non l'accueil) est-elle affichée ?
  ruban: null, // le ruban de potentiel (construit une fois)
  nbMoteursListe: 0, // nombre de moteurs de test du sous-jeu choisi, lu dans la réponse de l'API
  caseBaseTouchee: false, // la personne a-t-elle coché ou décoché « Enregistrer ce suivi » ? Son choix n'est alors plus écrasé
  suiviSuspendu: "", // après un conflit 409 : la raison pour laquelle ce moteur n'est plus enregistré (remis à "" par remettreAZero)
};

// Les éléments de la page (remplis par `demarrerSuivi`).
const el = {};

// ============================================================================================================
// 2. Remise à zéro, accueil, chargement du moteur ou du fichier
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
  etat.infosBase = {};
  etat.dernierNeuf = 0;
  etat.revele = false;
  etat.lecture = false;
  etat.occupe = false;
  etat.progression = "";
  etat.suiviSuspendu = "";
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
    sousJeu: etat.sousJeuChoisi,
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
 * @returns {Promise<boolean>} Vrai si le moteur est chargé et prêt à être rejoué.
 */
async function chargerMoteur() {
  const reglages = lireReglages();
  if (!reglages.numero) {
    return false;
  }
  etat.source = "test";
  remettreAZero();
  etat.moteur = null;
  etat.lignes = [];
  if (!etat.caseBaseTouchee) {
    el.caseBase.checked = true; // un moteur de test s'enregistre par défaut, tant que la personne n'a pas fait son choix
  }
  majAideMode();
  poserChargement("Chargement du moteur " + reglages.numero + " de " + reglages.sousJeu + "…");
  const generation = etat.generation;
  try {
    const moteur = await lireMoteurTest(reglages.sousJeu, reglages.numero, etat.controleur.signal);
    if (generation !== etat.generation) {
      return false;
    }
    etat.moteur = moteur;
    el.debut.max = String(moteur.nb_cycles);
    if (Number(el.debut.value) > moteur.nb_cycles) {
      el.debut.value = String(moteur.nb_cycles);
    }
    majSortieDebut();
    poserChargement("");
    preparerLignesTest();
    return true;
  } catch (erreur) {
    if (estAnnulation(erreur) || generation !== etat.generation) {
      return false;
    }
    poserChargement("");
    afficherErreur(erreur);
    rendre();
    return false;
  }
}

/**
 * Remplit le menu des moteurs de test d'un sous-jeu (GET /moteurs-test/{sous_jeu}). Une réponse qui n'est plus celle du
 * sous-jeu choisi est ignorée. Le nombre de moteurs affiché vient de la réponse de l'API.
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
    if (jeton !== etat.jetonListe || etat.sousJeuChoisi !== sousJeu) {
      return false; // le sous-jeu a changé entre-temps : cette liste n'est plus la bonne
    }
    vider(el.numero);
    for (let i = 0; i < reponse.moteurs.length; i++) {
      ajouterOption(el.numero, String(reponse.moteurs[i]), "Moteur " + reponse.moteurs[i]);
    }
    etat.statutsListe = reponse.statuts;
    etat.nbMoteursListe = reponse.moteurs.length;
    el.nbMoteurs.textContent = reponse.moteurs.length + " moteurs de test dans " + sousJeu + ".";
    afficherStatuts(el.statuts, elementsDeStatut()); // la section de statuts reste visible dès l'accueil
    poserChargement("");
    return true;
  } catch (erreur) {
    if (estAnnulation(erreur) || jeton !== etat.jetonListe) {
      return false;
    }
    poserChargement("");
    vider(el.numero); // la liste de l'ancien sous-jeu ne doit pas rester dans le menu
    etat.nbMoteursListe = 0;
    el.nbMoteurs.textContent = "";
    afficherErreur(erreur);
    return false;
  }
}

/**
 * Choisit un sous-jeu dans l'accueil : met en avant son segment et recharge la liste de ses moteurs.
 * @param {string} sousJeu "FD001" à "FD004".
 * @returns {Promise<boolean>} Vrai si la liste des moteurs de ce sous-jeu est prête.
 */
async function choisirSousJeu(sousJeu) {
  etat.sousJeuChoisi = sousJeu;
  const segments = el.segments.querySelectorAll(".segment");
  for (let i = 0; i < segments.length; i++) {
    const entree = segments[i].querySelector("input");
    const actif = entree.value === sousJeu;
    entree.checked = actif;
    if (actif) {
      segments[i].classList.add("segment-actif");
    } else {
      segments[i].classList.remove("segment-actif");
    }
  }
  return remplirListeMoteurs(sousJeu);
}

/**
 * « Tester un moteur au hasard » : tire un sous-jeu parmi les quatre, puis un moteur de ce sous-jeu (dans la liste donnée
 * par l'API), charge ses mesures et LANCE le rejeu automatiquement.
 * @returns {Promise<void>}
 */
async function testerAuHasard() {
  const sousJeu = SOUS_JEUX[Math.floor(Math.random() * SOUS_JEUX.length)].nom;
  const pret = await choisirSousJeu(sousJeu);
  if (!pret) {
    return;
  }
  await suivreMoteurTire();
}

/**
 * Tire un moteur au hasard dans la liste affichée (le sous-jeu choisi), le charge et lance le rejeu.
 * @returns {Promise<void>}
 */
async function suivreMoteurTire() {
  const nombre = el.numero.options.length;
  if (nombre === 0) {
    return;
  }
  el.numero.selectedIndex = Math.floor(Math.random() * nombre);
  await suivreMoteurChoisi();
}

/**
 * Charge le moteur choisi dans le menu et lance le rejeu dès qu'il est prêt.
 * @returns {Promise<void>}
 */
async function suivreMoteurChoisi() {
  const pret = await chargerMoteur();
  if (pret) {
    parcourir(true);
  }
}

/**
 * Revient à l'accueil : oublie le moteur ou le fichier chargé et remet le suivi à zéro.
 * @returns {void}
 */
function retourAccueil() {
  remettreAZero();
  etat.lignes = [];
  etat.moteur = null;
  etat.infoSousJeu = null;
  etat.source = "test";
  viderChampFichier();
  majAideMode();
  rendre();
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
  etat.source = "fichier";
  remettreAZero();
  etat.fichierChoisi = fichier;
  etat.lignes = [];
  etat.moteur = null;
  if (!etat.caseBaseTouchee) {
    el.caseBase.checked = false; // un fichier déposé ne s'enregistre pas par défaut, tant que la personne n'a pas fait son choix
  }
  majAideMode();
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
    // l'estimation au dernier cycle vient d'être calculée : on la garde et on l'affiche (sans enregistrement en base)
    etat.resultats[etat.lignes.length] = reponse;
    etat.infosBase[etat.lignes.length] = { enregistre: false, idMoteur: null, raison: "ce cycle a été calculé à la validation du fichier, sans enregistrement" };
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
// 3. Le rejeu : un calcul à la fois, avec enregistrement en base
// ============================================================================================================

/**
 * Fabrique le corps de la requête POST /predire pour les n premières lignes du suivi (voir `construireDemande`).
 * Ce corps ne contient PAS le champ « suivi » : il sert aussi à l'onglet Explication (voir `lireContexte`).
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
 * Fabrique le champ « suivi » (origine et référence du moteur en base) du moteur ou du fichier en cours, ou null si la case
 * « Enregistrer ce suivi dans la base » est décochée.
 * @returns {Object|null} {origine, reference}, ou null.
 */
function suiviPourBase() {
  if (!el.caseBase.checked) {
    return null;
  }
  const reglages = lireReglages();
  let numero = 0;
  if (etat.moteur) {
    numero = etat.moteur.numero;
  }
  let debut = 1;
  if (!reglages.origineConnue && etat.numeros.length > 0) {
    debut = etat.numeros[0]; // le premier cycle réellement rejoué (le début choisi pour un moteur de test, celui du fichier sinon)
  }
  return construireSuivi({
    source: etat.source,
    sousJeu: etat.sousJeuReel,
    numero: numero,
    empreinteFichier: etat.fichierEmpreinte,
    origineConnue: reglages.origineConnue,
    debut: debut,
  });
}

/**
 * Demande la prédiction des n premiers cycles, avec « suivi » si l'enregistrement est actif. Si l'API répond 409 (un cycle
 * est déjà en base avec d'autres valeurs), la prédiction est redemandée UNE fois sans « suivi » pour qu'elle s'affiche quand même.
 * @param {number} n Le nombre de lignes reçues.
 * @returns {Promise<Object>} {reponse, info} ; « info » dit ce que la base a vraiment fait : {enregistre, idMoteur, raison}.
 * @throws {ErreurApi} Toute erreur autre qu'un conflit 409 avec « suivi ».
 */
async function predireAvecSuivi(n) {
  const suivi = suiviPourBase();
  const demande = demandePour(n);
  if (suivi === null) {
    const reponseSans = await predire(demande, etat.controleur.signal);
    return { reponse: reponseSans, info: { enregistre: false, idMoteur: null, raison: "l'enregistrement est désactivé dans les réglages" } };
  }
  if (etat.suiviSuspendu !== "") {
    // un conflit 409 a déjà eu lieu pour ce moteur : on ne retente pas l'enregistrement à chaque pas
    const reponseSuspendue = await predire(demande, etat.controleur.signal);
    return { reponse: reponseSuspendue, info: { enregistre: false, idMoteur: null, raison: etat.suiviSuspendu } };
  }
  demande.suivi = suivi;
  try {
    const reponse = await predire(demande, etat.controleur.signal);
    let info = { enregistre: reponse.enregistre === true, idMoteur: reponse.id_moteur, raison: "" };
    if (!info.enregistre) {
      info.raison = raisonNonEnregistre(reponse);
    }
    return { reponse: reponse, info: info };
  } catch (erreur) {
    if (!(erreur instanceof ErreurApi) || erreur.statut !== 409) {
      throw erreur;
    }
    // conflit : ce moteur a déjà ce cycle en base avec d'autres valeurs. On calcule quand même, sans rien écrire.
    const reponseRetentee = await predire(demandePour(n), etat.controleur.signal);
    const detail = erreur.message.replace(/[. ]+$/, ""); // le point final du message de l'API ne doit pas doubler celui de la ligne
    const raisonConflit = "un cycle de ce moteur est déjà en base avec d'autres mesures (" + detail + ")";
    etat.suiviSuspendu = raisonConflit; // les pas suivants partent directement sans « suivi »
    return {
      reponse: reponseRetentee,
      info: { enregistre: false, idMoteur: null, raison: raisonConflit },
    };
  }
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
      const calcul = await predireAvecSuivi(n);
      if (generation !== etat.generation) {
        return false;
      }
      etat.resultats[n] = calcul.reponse;
      etat.infosBase[n] = calcul.info;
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
    texte = texte + " Alerte de maintenance : intervention à planifier.";
  } else {
    texte = texte + " Pas d'alerte.";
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
 * Met à jour la barre de rejeu : libellés, contrôles grisés, curseur du cycle (valeur et texte lu), progression.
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
 * Rend les phrases d'aide des réglages (mode, base de données) plus claires pour la personne qui choisit.
 * @returns {void}
 */
function majAideMode() {
  const reglages = lireReglages();
  if (reglages.origineConnue) {
    el.aideMode.textContent = "Les modèles de l'évaluation répondent, dont l'ensemble de 5 LSTM (modèle retenu sur FD001 et FD002 ; décision de l'équipe attendue sur FD003 et FD004). Ils lisent l'âge du moteur : le suivi part du cycle 1.";
  } else {
    el.aideMode.textContent = "Le suivi peut commencer à n'importe quel âge : les modèles « sans origine » ne lisent que les derniers cycles. Un peu moins précis qu'avec le premier vol connu quand le suivi part du cycle 1, mais peu sensibles à un suivi qui commence tard.";
  }
  el.blocDebut.hidden = reglages.origineConnue || etat.source !== "test";
  if (etat.source === "fichier") {
    el.aideBase.textContent = PHRASE_BASE_FICHIER;
  } else {
    el.aideBase.textContent = PHRASE_BASE_TEST;
  }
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
 * Formulations proches de `texte_source_intervalle` de app/vues/prediction_en_direct.py, avec en plus la réserve sur le cycle où la
 * couverture a été mesurée (le rejeu montre aussi des cycles de début de vie, où elle est plus faible).
 * @param {Object} intervalle L'intervalle renvoyé par l'API : {bas, haut, nature, niveau_vise, couverture_test}.
 * @returns {string} Par exemple « intervalle à 90 % calibré en validation ; couverture mesurée sur le test : 87 % ».
 */
export function texteSourceIntervalle(intervalle) {
  const couverture = intervalle.couverture_test;
  // la couverture n'est mesurée qu'au dernier cycle observé des moteurs de test : elle ne vaut pas à chaque cycle du rejeu
  const reserve = " (mesurée au dernier cycle des moteurs de test seulement ; plus faible en début de vie)";
  if (intervalle.nature === "dispersion") {
    if (couverture === null) {
      return "dispersion des 5 réseaux, non calibrée";
    }
    return "dispersion des 5 réseaux, non calibrée ; couverture mesurée : " + fr(100 * couverture, 0) + " %" + reserve;
  }
  let debut = "intervalle calibré en validation";
  if (intervalle.niveau_vise !== null) {
    debut = "intervalle à " + fr(100 * intervalle.niveau_vise, 0) + " % calibré en validation";
  }
  if (couverture === null) {
    return debut + " ; couverture sur le test non mesurée";
  }
  return debut + " ; couverture sur le test : " + fr(100 * couverture, 0) + " %" + reserve;
}

/**
 * Écrit l'intervalle en une phrase lisible par un non-spécialiste (une RUL ne peut pas être négative : la borne basse est ramenée à 0).
 * @param {Object|null} intervalle L'intervalle renvoyé par l'API, ou null.
 * @returns {string} Par exemple « Fourchette du modèle (90 % visé en validation) : entre 102,4 et 134,2 cycles. ».
 */
function phraseIntervalle(intervalle) {
  if (!intervalle) {
    return "Ce modèle ne donne pas de fourchette.";
  }
  // « probable » promettrait plus que ce qui est mesuré : la couverture ne l'est qu'au dernier cycle des moteurs de test
  let mot = "Fourchette du modèle";
  if (intervalle.niveau_vise !== null && intervalle.niveau_vise !== undefined) {
    mot = "Fourchette du modèle (" + fr(100 * intervalle.niveau_vise, 0) + " % visé en validation)";
  }
  if (intervalle.nature === "dispersion") {
    mot = "Fourchette indicative";
  }
  return mot + " : entre " + fr(Math.max(intervalle.bas, 0), 1) + " et " + fr(intervalle.haut, 1) + " cycles.";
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
  let texte = "[" + fr(Math.max(intervalle.bas, 0), 1) + " ; " + fr(intervalle.haut, 1) + "] ";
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
 * Fabrique la cellule « Intervalle et source » du tableau des modèles : les bornes sur une seule ligne, puis la source en dessous.
 * @param {Object|null} intervalle L'intervalle renvoyé par l'API, ou null.
 * @returns {HTMLElement} La cellule <td>.
 */
function creerCelluleIntervalle(intervalle) {
  const cellule = creer("td", "cellule-texte cellule-intervalle");
  if (!intervalle) {
    cellule.textContent = "pas d'intervalle";
    return cellule;
  }
  cellule.appendChild(creer("span", "intervalle-bornes", "[" + fr(Math.max(intervalle.bas, 0), 1) + " ; " + fr(intervalle.haut, 1) + "]"));
  // la source, sans les bornes : on reprend la version courte et on retire le crochet de tête
  const complet = texteIntervalleCourt(intervalle);
  const fin = complet.indexOf("] ");
  cellule.appendChild(creer("span", "intervalle-source", complet.substring(fin + 2)));
  return cellule;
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
 * Met à jour la fiche verdict : nom du modèle retenu, grand chiffre de RUL, ruban de potentiel, fourchette en une phrase,
 * état en clair (« Pas d'alerte » ou « Alerte : intervention à planifier »), vérité après révélation, fiabilité (mode sans
 * origine). Les éléments existent déjà : on change seulement leur texte. L'alerte est recalculée ICI avec le seuil courant
 * (règle de src/alertes.py : RUL prédite <= seuil), sans nouvel appel.
 * @param {Object} reponse La réponse du cycle courant.
 * @returns {void}
 */
function majHero(reponse) {
  const cle = cleMisEnAvant(reponse);
  const modele = reponse.modeles[cle];
  const seuil = seuilCourant();
  const alerte = enAlerte(modele.rul, seuil);
  el.heroNom.textContent = modele.nom;
  el.heroRetenu.hidden = cle !== CLE_MODELE_RETENU;
  el.heroRetenu.textContent = "modèle " + texteBadgeRetenu(etat.sousJeuReel);
  el.heroRul.textContent = fr(modele.rul, 1);
  el.heroCycle.textContent = String(reponse.cycle_final);

  // la couleur du filet supérieur de la fiche suit l'état : vert sans alerte, rouge en alerte
  if (alerte) {
    el.hero.className = "fiche fiche-verdict fiche-alerte";
  } else {
    el.hero.className = "fiche fiche-verdict fiche-ok";
  }

  // combien de modèles sont en alerte avec le seuil courant
  let enAlerteNombre = 0;
  const cles = Object.keys(reponse.modeles);
  for (let i = 0; i < cles.length; i++) {
    if (enAlerte(reponse.modeles[cles[i]].rul, seuil)) {
      enAlerteNombre = enAlerteNombre + 1;
    }
  }

  // ruban de potentiel : repère de la RUL, fourchette, zone d'alerte, vraie RUL après révélation
  const veriteVisible = etat.revele && etat.verite !== null;
  let bas = null;
  let haut = null;
  if (modele.intervalle) {
    bas = modele.intervalle.bas;
    haut = modele.intervalle.haut;
  }
  let vraie = null;
  if (veriteVisible) {
    vraie = etat.verite[etat.t - 1];
  }
  mettreAJourRuban(etat.ruban, { rul: modele.rul, bas: bas, haut: haut, seuil: seuil, alerte: alerte, vraie: vraie });

  el.heroIntervalle.textContent = phraseIntervalle(modele.intervalle);
  if (modele.intervalle) {
    el.heroSource.textContent = "Source : " + texteSourceIntervalle(modele.intervalle) + ".";
  } else {
    el.heroSource.textContent = "";
  }

  // état en clair (la règle existante : alerte si la RUL prédite est inférieure ou égale au seuil)
  if (alerte) {
    el.heroAlerte.className = "etat-verdict etat-verdict-alerte";
    el.heroAlerte.textContent = "Alerte : intervention à planifier";
    el.heroDetailAlerte.textContent = "La RUL prédite est inférieure ou égale au seuil d'alerte de " + fr(seuil, 0) + " cycles. " + phraseModelesEnAlerte(enAlerteNombre, cles.length);
  } else {
    el.heroAlerte.className = "etat-verdict etat-verdict-ok";
    el.heroAlerte.textContent = "Pas d'alerte";
    el.heroDetailAlerte.textContent = "La RUL prédite dépasse le seuil d'alerte de " + fr(seuil, 0) + " cycles. " + phraseModelesEnAlerte(enAlerteNombre, cles.length);
  }

  // après révélation : vraie RUL, écart, statut d'alerte
  el.heroVerite.hidden = !veriteVisible;
  if (veriteVisible) {
    const statut = classerAlerte(alerte, vraie, seuil);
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
 * Fabrique une ligne de tableau (<tr>) : le nom du modèle en en-tête de ligne, puis des cellules de texte.
 * @param {string} classe La classe de la ligne (ou "").
 * @param {HTMLElement} nom Le contenu de la première cellule.
 * @param {Array<string>} cellules Les textes des cellules suivantes.
 * @returns {HTMLElement} La ligne.
 */
function creerLigneModele(classe, nom, cellules) {
  const ligne = creer("tr", classe);
  const entete = creer("th");
  entete.setAttribute("scope", "row");
  entete.appendChild(nom);
  ligne.appendChild(entete);
  for (let i = 0; i < cellules.length; i++) {
    ligne.appendChild(creer("td", "", cellules[i]));
  }
  return ligne;
}

/**
 * Écrit le mot du badge du modèle mis en avant : « retenu » seulement là où la décision est actée (FD001 et FD002).
 * @param {string} sousJeu Le sous-jeu en cours de rejeu.
 * @returns {string} « retenu » ou « mis en avant ».
 */
function texteBadgeRetenu(sousJeu) {
  if (retenuActeSur(sousJeu)) {
    return "retenu";
  }
  return "mis en avant";
}

/**
 * Met à jour le tableau « Tous les modèles » : trois groupes titrés (deep learning, machine learning, référence sans apprentissage), une ligne par modèle
 * (RUL prédite, intervalle, alerte) ; un modèle absent du serveur devient une ligne discrète « non déployé sur ce serveur » ;
 * après révélation : vraie RUL, écart, statut d'alerte.
 * @param {Object} reponse La réponse du cycle courant.
 * @returns {void}
 */
function majTableau(reponse) {
  const cles = ordreDesModeles(reponse);
  const seuil = seuilCourant();
  const veriteVisible = etat.revele && etat.verite !== null;
  const analyse = analyserAvertissements(reponse.avertissements);
  vider(el.conteneurTableau);
  // la note sur le plafond ne s'affiche que si la vraie RUL dépasse le plafond, avec la part calculée du plafond dans l'écart
  let phraseEcart = "";
  if (veriteVisible) {
    const retenu = reponse.modeles[CLE_MODELE_RETENU];
    if (retenu) {
      phraseEcart = phrasePlafond(retenu.rul, etat.verite[etat.t - 1], RUL_PLAFOND, fr);
    }
  }
  el.noteEcart.hidden = phraseEcart === "";
  el.noteEcart.textContent = phraseEcart;

  const entetes = ["Modèle", "RUL prédite (cycles)", "Intervalle et source", "Alerte"];
  if (veriteVisible) {
    entetes.push("Vraie RUL", "Écart", "Statut d'alerte");
  }
  const conteneur = creerDefile("Tableau de tous les modèles", "defile-libre");
  const tableau = creer("table", "tableau tableau-modeles tableau-empile");
  tableau.appendChild(creer("caption", "", "RUL prédite par chaque modèle au cycle " + reponse.cycle_final));
  const tete = creer("thead");
  const ligneTete = creer("tr");
  for (let i = 0; i < entetes.length; i++) {
    const cellule = creer("th", "", entetes[i]);
    cellule.setAttribute("scope", "col");
    if (i === 2 || i === 3 || i === 6) {
      cellule.className = "cellule-texte"; // les colonnes de texte (intervalle, alerte, statut) s'alignent à gauche comme leurs cellules
    }
    ligneTete.appendChild(cellule);
  }
  tete.appendChild(ligneTete);
  tableau.appendChild(tete);

  const groupes = [{ famille: "deep", titre: "Deep learning" }, { famille: "machine", titre: "Machine learning" }, { famille: "reference", titre: "Référence sans apprentissage" }];
  for (let g = 0; g < groupes.length; g++) {
    const corps = creer("tbody");
    const ligneGroupe = creer("tr", "groupe-modeles");
    const titreGroupe = creer("th", "", groupes[g].titre);
    titreGroupe.setAttribute("scope", "rowgroup");
    titreGroupe.setAttribute("colspan", String(entetes.length));
    ligneGroupe.appendChild(titreGroupe);
    corps.appendChild(ligneGroupe);
    let nbLignes = 0;

    // les modèles présents dans la réponse
    for (let i = 0; i < cles.length; i++) {
      if (familleDuModele(cles[i]) !== groupes[g].famille) {
        continue;
      }
      const modele = reponse.modeles[cles[i]];
      const alerte = enAlerte(modele.rul, seuil);
      let texteAlerte = "Pas d'alerte";
      if (alerte) {
        texteAlerte = "Alerte";
      }
      const nom = creer("span", "nom-modele");
      nom.appendChild(creer("span", "", modele.nom));
      if (cles[i] === CLE_MODELE_RETENU) {
        nom.appendChild(creer("span", "badge badge-retenu", texteBadgeRetenu(etat.sousJeuReel)));
      }
      const cellules = [fr(modele.rul, 1), texteIntervalleCourt(modele.intervalle), texteAlerte];
      if (veriteVisible) {
        const vraie = etat.verite[etat.t - 1];
        cellules.push(fr(vraie, 1), frSigne(modele.rul - vraie, 1), classerAlerte(alerte, vraie, seuil));
      }
      let classe = "";
      if (cles[i] === CLE_MODELE_RETENU) {
        classe = "ligne-retenue";
      }
      const ligne = creerLigneModele(classe, nom, cellules);
      ligne.replaceChild(creerCelluleIntervalle(modele.intervalle), ligne.children[2]); // l'intervalle et sa source se lisent à gauche
      ligne.children[3].className = "cellule-texte"; // l'alerte aussi
      if (veriteVisible) {
        ligne.children[6].className = "cellule-texte"; // le statut d'alerte (texte long)
      }
      corps.appendChild(ligne);
      nbLignes = nbLignes + 1;
    }

    // les modèles absents du serveur : une ligne discrète au lieu d'un encadré d'avertissement
    for (let i = 0; i < analyse.indisponibles.length; i++) {
      if (familleDuNom(analyse.indisponibles[i].nom) !== groupes[g].famille) {
        continue;
      }
      const absent = analyse.indisponibles[i];
      // une seule cellule qui couvre toutes les colonnes de chiffres
      const ligneAbsent = creerLigneModele("ligne-absente", creer("span", "", absent.nom), ["non déployé sur ce serveur"]);
      ligneAbsent.children[1].setAttribute("colspan", String(entetes.length - 1));
      ligneAbsent.children[1].className = "cellule-texte";
      if (absent.raison !== "") {
        ligneAbsent.children[1].setAttribute("title", absent.raison);
      }
      corps.appendChild(ligneAbsent);
      nbLignes = nbLignes + 1;
    }

    if (nbLignes > 0) {
      tableau.appendChild(corps);
    }
  }
  etiqueterCellules(tableau);
  conteneur.appendChild(tableau);
  el.conteneurTableau.appendChild(conteneur);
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
  let hauteur = 300;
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
 * Met à jour la ligne qui dit la vérité sur l'enregistrement en base du cycle courant : « Enregistré en base : moteur n° 12 »
 * avec un bouton vers l'onglet Historique, ou « Non enregistré : » suivi de la raison.
 * @returns {void}
 */
function majLigneBase() {
  const info = etat.infosBase[etat.t];
  const visible = etat.lignes.length > 0 && etat.t > 0 && Boolean(info);
  el.ligneBase.hidden = !visible;
  if (!visible) {
    return;
  }
  if (info.enregistre && info.idMoteur !== null) {
    el.ligneBase.className = "ligne-base ligne-base-ok";
    el.texteBase.textContent = "Enregistré en base : moteur n° " + info.idMoteur + ".";
    el.voirHistorique.hidden = false;
    el.voirHistorique.setAttribute("data-id-moteur", String(info.idMoteur));
  } else {
    el.ligneBase.className = "ligne-base ligne-base-non";
    el.texteBase.textContent = "Non enregistré : " + info.raison + ".";
    // un moteur déjà en base (écriture partielle) reste consultable
    if (info.idMoteur !== null && info.idMoteur !== undefined) {
      el.voirHistorique.hidden = false;
      el.voirHistorique.setAttribute("data-id-moteur", String(info.idMoteur));
    } else {
      el.voirHistorique.hidden = true;
    }
  }
}

/**
 * Rassemble les éléments de la section « Ce qui est réel, simulé ou préenregistré » : ce que dit l'API, plus ce que la page ajoute.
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
  if (etat.lignes.length > 0) {
    elements.push({
      noms: "rejeu cycle par cycle", statut: STATUT_SIMULE,
      source: "le navigateur envoie les cycles reçus jusqu'à t, par pas de " + etat.pas + " ; aucun avion réel",
    });
  }
  if (etat.source === "test" && etat.lignes.length > 0) {
    elements.push({
      noms: "vraie RUL", statut: STATUT_PREENREGISTRE,
      source: "RUL_" + etat.sousJeuReel + ".txt (jeu de test NASA C-MAPSS), cachée jusqu'à la révélation",
    });
  }
  const info = etat.infosBase[etat.t];
  if (info && info.enregistre) {
    elements.push({
      noms: "prédictions enregistrées", statut: STATUT_REEL,
      source: "base SQLite de ce serveur, consultable dans l'onglet Historique",
    });
  }
  return elements;
}

/**
 * Écrit la barre « moteur » (source, sous-jeu, numéro ou nom du fichier, nombre de cycles).
 * @returns {void}
 */
function majBarreMoteur() {
  vider(el.resume);
  if (etat.source === "test" && etat.moteur) {
    ajouter(el.resume, [
      creer("strong", "", "Moteur de test n° " + etat.moteur.numero),
      document.createTextNode(", sous-jeu " + etat.moteur.sous_jeu + ", " + etat.moteur.nb_cycles + " cycles de mesures."),
    ]);
  } else if (etat.source === "fichier" && etat.lignes.length > 0 && etat.infoSousJeu) {
    let detecte = "indiqué";
    if (etat.infoSousJeu.detecte) {
      detecte = "détecté sur le fichier entier";
    }
    let texte = ", " + etat.lignes.length + " cycles de mesures. Sous-jeu " + etat.infoSousJeu.sousJeu + " (" + detecte + "). " + etat.infoSousJeu.raison;
    if (etat.fichierTrie) {
      texte = texte + " Les lignes n'étaient pas dans l'ordre des cycles : la page les a triées pour le rejeu.";
    }
    ajouter(el.resume, [creer("strong", "", "Fichier « " + etat.fichierNom + " »"), document.createTextNode(texte)]);
  }
}

/**
 * Met à jour tout l'onglet à partir de l'état. Aucun élément n'est reconstruit sauf le dessin, le contenu des tableaux
 * et la section de statuts : le focus clavier et le <details> ouvert restent en place.
 * @returns {void}
 */
function rendre() {
  const avaitMoteur = etat.moteurVisible;
  etat.moteurVisible = etat.lignes.length > 0;
  el.accueil.hidden = etat.moteurVisible;
  el.vueMoteur.hidden = !etat.moteurVisible;
  majCommandes();
  afficherStatuts(el.statuts, elementsDeStatut());

  // phrase vraie pour la source choisie (voir PHRASE_GARANTIE_*)
  if (etat.source === "fichier") {
    el.garantie.textContent = PHRASE_GARANTIE_FICHIER;
  } else {
    el.garantie.textContent = PHRASE_GARANTIE_TEST;
  }

  // le bouton qui vient de disparaître avait le focus : on le donne au contrôle suivant logique
  if (etat.moteurVisible && !avaitMoteur) {
    el.lecture.focus();
  } else if (!etat.moteurVisible && avaitMoteur) {
    el.hasardGlobal.focus();
  }

  if (!etat.moteurVisible) {
    el.resultatComplet.hidden = true;
    el.ligneBase.hidden = true;
    return;
  }
  majBarreMoteur();
  majLigneBase();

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

  // avertissements de l'API : les modèles absents sont des lignes du tableau ; la raison de fiabilité est déjà dans la fiche
  // quand l'estimation est peu fiable ; le reste reste affiché, dans une notice compacte
  let raisonFiabilite = "";
  if (reponse.fiabilite && !reponse.fiabilite.fiable) {
    raisonFiabilite = reponse.fiabilite.raison;
  }
  const analyse = analyserAvertissements(reponse.avertissements);
  vider(el.listeAvertissements);
  let nombre = 0;
  for (let i = 0; i < analyse.autres.length; i++) {
    if (analyse.autres[i] !== raisonFiabilite) {
      el.listeAvertissements.appendChild(creer("li", "", analyse.autres[i]));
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
    accueil: "accueil", vueMoteur: "vue-moteur", hasardGlobal: "btn-hasard-global", depot: "btn-depot", champFichier: "champ-fichier",
    segments: "segments-sous-jeu", numero: "numero-moteur", lancerMoteur: "btn-lancer-moteur", hasard: "btn-hasard", nbMoteurs: "nb-moteurs",
    changer: "btn-changer", panneau: "panneau-suivi",
    sousJeuFichier: "sous-jeu-fichier", modeOrigine: "mode-origine", modeSans: "mode-sans", aideMode: "aide-mode",
    blocDebut: "bloc-debut", debut: "debut-suivi", sortieDebut: "sortie-debut", seuil: "seuil-alerte", sortieSeuil: "sortie-seuil",
    choixPas: "choix-pas", caseBase: "case-base", aideBase: "aide-base",
    chargement: "etat-chargement", erreur: "zone-erreur", resume: "resume-source", commandes: "commandes",
    lecture: "btn-lecture", suivant: "btn-suivant", dernier: "btn-dernier",
    curseurCycle: "curseur-cycle", sortieCycle: "sortie-cycle", etatCalcul: "etat-calcul", reveler: "btn-reveler",
    veriteInconnue: "verite-inconnue", expliquer: "btn-expliquer", vide: "zone-vide", resultatComplet: "resultat-complet", statuts: "statuts-suivi",
    annonce: "annonce-suivi", garantie: "garantie", ligneBase: "ligne-base", texteBase: "texte-base", voirHistorique: "btn-voir-historique",
    hero: "hero", heroNom: "hero-nom", heroRetenu: "hero-retenu", heroRul: "hero-rul",
    heroCycle: "hero-cycle", heroJauge: "hero-jauge", heroIntervalle: "hero-intervalle",
    heroSource: "hero-source", heroAlerte: "hero-alerte", heroDetailAlerte: "hero-detail-alerte", heroVerite: "hero-verite", heroVraie: "hero-vraie",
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
 * Construit les quatre segments « FD001 » à « FD004 » de l'accueil, chacun avec sa description du jeu de données.
 * @returns {void}
 */
function construireSegments() {
  for (let i = 0; i < SOUS_JEUX.length; i++) {
    const segment = creer("label", "segment");
    const entree = creer("input");
    entree.type = "radio";
    entree.name = "sous-jeu-choisi";
    entree.value = SOUS_JEUX[i].nom;
    segment.appendChild(entree);
    ajouter(segment, [creer("span", "segment-nom", SOUS_JEUX[i].nom), creer("span", "segment-detail", SOUS_JEUX[i].description)]);
    entree.addEventListener("change", function () {
      choisirSousJeu(SOUS_JEUX[i].nom);
    });
    el.segments.appendChild(segment);
  }
}

/**
 * Remet le champ fichier à vide : rechoisir le même fichier déclenchera de nouveau « change ».
 * @returns {void}
 */
function viderChampFichier() {
  el.champFichier.value = "";
  etat.fichierChoisi = null;
  etat.fichierNom = "";
  etat.fichierEmpreinte = "";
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
 * Prend en charge un fichier choisi ou déposé.
 * @param {File} fichier Le fichier.
 * @returns {void}
 */
function recevoirFichier(fichier) {
  chargerFichier(fichier);
}

/**
 * Dit si un glisser en cours porte un fichier (et non du texte ou un lien glissé dans la page).
 * @param {DragEvent} evenement L'événement dragover ou drop.
 * @returns {boolean} Vrai si l'un des types glissés est « Files ».
 */
function glisseUnFichier(evenement) {
  if (!evenement.dataTransfer || !evenement.dataTransfer.types) {
    return false;
  }
  const types = Array.from(evenement.dataTransfer.types);
  return types.indexOf("Files") !== -1;
}

/**
 * Branche le choix et le glisser-déposer d'un fichier : le bouton « Déposer un fichier de mesures » ouvre le choix de
 * fichier ; on peut aussi glisser un fichier n'importe où dans la page tant que l'onglet Diagnostic est affiché. Les écouteurs sont
 * sur le document : un fichier lâché hors du panneau (bandeau, pied de page) ferait sinon ouvrir le fichier par le navigateur,
 * qui quitterait l'application. Sur un autre onglet, le dépôt est refusé sans rien faire (le rejeu en cours n'est pas perdu).
 * @returns {void}
 */
function brancherDepot() {
  el.depot.addEventListener("click", function () {
    el.champFichier.click();
  });
  document.addEventListener("dragover", function (evenement) {
    if (!glisseUnFichier(evenement)) {
      return;
    }
    evenement.preventDefault();
    if (!el.panneau.hidden) {
      el.panneau.classList.add("depot-survol");
    }
  });
  document.addEventListener("dragleave", function (evenement) {
    // le survol d'un enfant envoie aussi « dragleave » : on ne retire la marque que si le pointeur quitte la fenêtre
    if (evenement.relatedTarget === null) {
      el.panneau.classList.remove("depot-survol");
    }
  });
  document.addEventListener("drop", function (evenement) {
    if (!glisseUnFichier(evenement)) {
      return;
    }
    evenement.preventDefault();
    el.panneau.classList.remove("depot-survol");
    if (el.panneau.hidden) {
      return; // un autre onglet est affiché : le fichier n'est pas pris en compte
    }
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
 * Décrit le moteur et le cycle courants, pour l'onglet « Explication ». Le corps de la demande ne contient
 * que les lignes reçues jusqu'au cycle t (même fonction `construireDemande` que le rejeu), sans champ « suivi ».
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
 * Appelée à chaque ouverture de l'onglet Diagnostic : redessine le graphique à la largeur réelle du panneau.
 * @returns {void}
 */
export function ouvrirSuivi() {
  // le panneau vient d'être affiché : le graphique est redessiné à sa largeur réelle (un redimensionnement fait ailleurs l'a ignoré)
  if (etat.resultats[etat.t]) {
    majGraphique(etat.resultats[etat.t]);
  }
}

/**
 * Démarre l'onglet : trouve les éléments, construit les segments et le ruban, branche les commandes, charge la liste des
 * moteurs du premier sous-jeu. L'onglet s'ouvre sur l'accueil : aucun moteur n'est chargé avant que la personne agisse.
 * @returns {Promise<void>}
 */
export async function demarrerSuivi() {
  trouverElements();
  construireSegments();
  for (let i = 0; i < SOUS_JEUX.length; i++) {
    ajouterOption(el.sousJeuFichier, SOUS_JEUX[i].nom, SOUS_JEUX[i].nom);
  }
  etat.ruban = creerRuban();
  el.heroJauge.appendChild(etat.ruban.element);
  remettreAZero();
  majAideMode();
  majSortieSeuil();
  majSortieDebut();

  el.hasardGlobal.addEventListener("click", testerAuHasard);
  el.lancerMoteur.addEventListener("click", suivreMoteurChoisi);
  el.hasard.addEventListener("click", suivreMoteurTire);
  el.changer.addEventListener("click", retourAccueil);
  el.voirHistorique.addEventListener("click", function () {
    const identifiant = Number(el.voirHistorique.getAttribute("data-id-moteur"));
    document.dispatchEvent(new CustomEvent("aero:ouvrir-historique", { detail: { idMoteur: identifiant } }));
  });
  el.sousJeuFichier.addEventListener("change", changerReglage);
  el.modeOrigine.addEventListener("change", changerReglage);
  el.modeSans.addEventListener("change", changerReglage);
  el.debut.addEventListener("input", majSortieDebut);
  el.debut.addEventListener("change", changerReglage);
  el.seuil.addEventListener("input", changerSeuil);
  el.caseBase.addEventListener("change", function () {
    etat.caseBaseTouchee = true; // le choix de la personne ne sera plus remplacé par la valeur par défaut
  });
  brancherDepot();
  brancherRejeu();

  let minuterie = null;
  window.addEventListener("resize", function () {
    clearTimeout(minuterie);
    minuterie = setTimeout(function () {
      // panneau caché : sa largeur mesurée vaut 0 et le graphique reprendrait la largeur de repli ; il est redessiné à la réouverture
      if (!el.panneau.hidden && etat.resultats[etat.t]) {
        majGraphique(etat.resultats[etat.t]);
      }
    }, 150); // le graphique reprend la largeur disponible
  });

  rendre();
  await choisirSousJeu("FD001");
}
