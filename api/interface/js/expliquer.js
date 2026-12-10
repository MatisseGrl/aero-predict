// expliquer.js : l'onglet « Explication ». Il explique le moteur et le cycle COURANTS de l'onglet
// « Diagnostic » : quels capteurs poussent la RUL prédite vers le haut ou vers le bas.
//
// L'appel à l'API (POST /expliquer) n'est fait qu'À LA DEMANDE (bouton « Expliquer ce cycle », ou changement de modèle),
// jamais à chaque pas du rejeu. Il n'envoie que les cycles reçus jusqu'à t, comme le rejeu (voir suivi.js, lireContexte).
// Les éléments de la page existent déjà dans index.html : on change leur contenu sans les reconstruire.
//
// RÈGLE CONTRE LES AFFICHAGES PÉRIMÉS : chaque explication est rangée sous une clé « contexte + modèle ». Tout changement
// (autre modèle, autre cycle, autre moteur) annule la requête en vol et avance `etat.generation` ; une réponse n'est
// affichée que si sa clé est celle du contexte et du modèle choisis AU MOMENT où elle s'affiche.

import { creer, vider, fr, frSigne, creerTableau } from "./outils.js";
import { expliquer, lireImportance, ErreurApi, estAnnulation } from "./appels.js";
import { dessinerCascade, dessinerBandeFenetre, dessinerBarresSignees } from "./graphiques.js";
import { afficherStatuts } from "./statuts.js";
import { calculerCascade, sensEcrit } from "./pur.js";
import { lireContexte } from "./suivi.js";

const NB_VARIABLES = 8; // capteurs détaillés dans la cascade ; les autres sont regroupés
const NB_LIGNES_CLASSEMENT = 10; // lignes du classement global dessinées (le tableau les donne toutes)
const SEUIL_COMPLETUDE = 0.02; // écart de complétude accepté par les tests (tests/test_explicabilite_reseaux.py), en cycles
const SEUIL_ADDITIVITE = 0.001; // écart d'additivité accepté pour les arbres (tests/test_api_explication.py), en cycles
const MESSAGE_AUCUN_MOTEUR = "Aucun moteur n'est chargé. Lancez d'abord un diagnostic : testez un moteur au hasard ou déposez un fichier de mesures, laissez le rejeu avancer jusqu'au cycle voulu, puis revenez ici.";

// Les modèles qu'on peut expliquer, par mode (clés de l'API). Random Forest et la référence naïve n'ont pas d'explication.
const MODELES_ORIGINE = [
  { cle: "lstm", nom: "LSTM (5 réseaux)" }, // sans « modèle retenu » : la décision n'est actée que sur FD001 et FD002 (voir RESERVE_RETENU dans pur.js)
  { cle: "cnn1d", nom: "CNN 1D" },
  { cle: "xgboost_phase3", nom: "XGBoost" },
  { cle: "lightgbm", nom: "LightGBM" },
];
const MODELES_SANS_ORIGINE = [
  { cle: "xgboost_sans_origine", nom: "XGBoost sans origine" },
  { cle: "lightgbm_sans_origine", nom: "LightGBM sans origine" },
];

const etat = {
  contexte: null, // le moteur et le cycle expliqués (voir lireContexte de suivi.js)
  modeOrigine: null, // mode du menu des modèles (true : premier vol connu)
  affiche: null, // {cle, contexte, reponse} : ce qui est affiché à l'écran, avec la clé de SA requête
  cache: {}, // clé (contexte + modèle) -> réponse de /expliquer
  importance: {}, // sous-jeu -> réponse de la route d'importance
  controleur: null, // AbortController de la demande en cours
  controleurImportance: null, // AbortController de la lecture du classement
  generation: 0, // augmente à chaque changement : une réponse tardive est ignorée
  occupe: false, // une explication est-elle en cours de calcul ?
  cleEnCours: "", // la clé de la demande en cours
};

const el = {};

/**
 * Récupère les éléments de la page par leur identifiant.
 * @returns {void}
 */
function trouverElements() {
  const ids = {
    erreur: "exp-erreur", contexte: "exp-contexte", modele: "exp-modele", calculer: "exp-calculer",
    chargement: "exp-chargement", vide: "exp-vide", videBloc: "exp-vide-bloc", videTitre: "exp-vide-titre", allerDiagnostic: "exp-aller-diagnostic", resultat: "exp-resultat", titre: "exp-titre", brut: "exp-brut",
    fiabilite: "exp-fiabilite", avertissements: "exp-avertissements", listeAvertissements: "exp-liste-avertissements",
    cascade: "exp-cascade", tableau: "exp-tableau", fenetreBloc: "exp-fenetre-bloc", fenetre: "exp-fenetre",
    fenetreTableau: "exp-fenetre-tableau",
    methodeTexte: "exp-methode-texte", controle: "exp-controle", limites: "exp-limites", duree: "exp-duree",
    global: "exp-global", globalIntro: "exp-global-intro", globalGraphique: "exp-global-graphique",
    globalTableau: "exp-global-tableau", statuts: "statuts-explication", annonce: "annonce-explication",
  };
  const noms = Object.keys(ids);
  for (let i = 0; i < noms.length; i++) {
    el[noms[i]] = document.getElementById(ids[noms[i]]);
  }
}

/**
 * Montre une erreur (zone d'alerte toujours présente dans la page). Le message vient de l'API : posé en texte brut.
 * @param {Error} erreur L'erreur attrapée.
 * @returns {void}
 */
function afficherErreur(erreur) {
  let message = "Une erreur inattendue s'est produite dans la page.";
  if (erreur instanceof ErreurApi) {
    message = erreur.message;
  }
  el.erreur.textContent = message;
}

/**
 * Donne les modèles explicables du mode courant.
 * @param {boolean} origineConnue Vrai pour le mode « premier vol connu ».
 * @returns {Array<Object>} La liste {cle, nom}.
 */
function modelesDuMode(origineConnue) {
  if (origineConnue) {
    return MODELES_ORIGINE;
  }
  return MODELES_SANS_ORIGINE;
}

/**
 * Remplit le menu des modèles pour le mode du contexte (en gardant le choix précédent s'il existe encore dans ce mode).
 * Par défaut : l'ensemble LSTM en premier vol connu, XGBoost sans origine sinon.
 * @param {boolean} origineConnue Le mode du contexte.
 * @returns {void}
 */
function remplirModeles(origineConnue) {
  if (etat.modeOrigine === origineConnue) {
    return;
  }
  const ancien = el.modele.value;
  etat.modeOrigine = origineConnue;
  vider(el.modele);
  const liste = modelesDuMode(origineConnue);
  let garde = false;
  for (let i = 0; i < liste.length; i++) {
    const option = creer("option", "", liste[i].nom);
    option.value = liste[i].cle;
    el.modele.appendChild(option);
    if (liste[i].cle === ancien) {
      garde = true;
    }
  }
  if (garde) {
    el.modele.value = ancien;
  } else {
    el.modele.value = liste[0].cle;
  }
}

/**
 * Donne la clé « contexte + modèle » de ce qui est choisi MAINTENANT (lue dans l'onglet « Suivre » et dans le menu).
 * @returns {string} La clé, ou "" s'il n'y a aucun contexte.
 */
function cleCourante() {
  const contexte = lireContexte();
  if (!contexte) {
    return "";
  }
  return contexte.signature + "|" + el.modele.value;
}

/**
 * Annule la demande en cours (requête et affichage à venir) et avance la génération : toute réponse tardive sera ignorée.
 * @returns {void}
 */
function annulerEnCours() {
  if (etat.controleur) {
    etat.controleur.abort();
  }
  etat.controleur = null;
  etat.generation = etat.generation + 1;
  etat.occupe = false;
  etat.cleEnCours = "";
  el.chargement.textContent = "";
}

/**
 * Écrit la ligne de contexte : moteur, sous-jeu, cycle t, mode, et grise le bouton s'il n'y a rien à expliquer.
 * @param {Object|null} contexte Le contexte (voir lireContexte), ou null.
 * @returns {void}
 */
function afficherContexte(contexte) {
  if (!contexte) {
    el.contexte.textContent = "Aucun moteur à expliquer pour l'instant.";
    el.calculer.setAttribute("aria-disabled", "true");
    return;
  }
  let mode = "sans origine";
  if (contexte.origineConnue) {
    mode = "premier vol connu";
  }
  el.contexte.textContent = "Moteur expliqué : " + contexte.description + ", sous-jeu " + contexte.sousJeu + ", au cycle " + contexte.cycle + " (mode " + mode + ").";
  if (etat.occupe) {
    el.calculer.setAttribute("aria-disabled", "true");
  } else {
    el.calculer.removeAttribute("aria-disabled");
  }
}

/**
 * Montre le message « rien à afficher » (pas de moteur, pas encore calculé, ou modèle non disponible) et efface l'ancien résultat.
 * @param {string} message Le message.
 * @param {boolean} annoncer Vrai pour aussi l'annoncer aux lecteurs d'écran (modèle non disponible).
 * @returns {void}
 */
function afficherVide(message, annoncer) {
  el.vide.textContent = message;
  el.videBloc.hidden = false;
  // le bouton vers le diagnostic n'a de sens que sans moteur chargé
  el.allerDiagnostic.hidden = etat.contexte !== null;
  if (etat.contexte === null) {
    el.videTitre.textContent = "Lancez d'abord un diagnostic";
  } else if (annoncer) {
    el.videTitre.textContent = "Explication indisponible pour ce modèle";
  } else {
    el.videTitre.textContent = "Explication pas encore calculée";
  }
  el.resultat.hidden = true;
  el.global.hidden = true;
  etat.affiche = null;
  if (annoncer) {
    el.annonce.textContent = message;
  }
}

/**
 * Appelée quand l'onglet s'ouvre : met à jour la ligne de contexte et le menu, sans appeler l'API. Un résultat qui n'est
 * pas celui du contexte courant n'est jamais laissé à l'écran : la personne est invitée à relancer le calcul.
 * @returns {void}
 */
export function ouvrirExplication() {
  etat.contexte = lireContexte();
  afficherContexte(etat.contexte);
  if (!etat.contexte) {
    annulerEnCours();
    afficherVide(MESSAGE_AUCUN_MOTEUR, false);
    afficherStatuts(el.statuts, []);
    return;
  }
  remplirModeles(etat.contexte.origineConnue);
  const cle = cleCourante();
  if (etat.occupe && etat.cleEnCours === cle) {
    return; // le calcul de CE contexte est déjà en route
  }
  if (etat.occupe) {
    annulerEnCours();
  }
  if (etat.cache[cle]) {
    afficher(etat.cache[cle], etat.contexte, cle);
  } else if (!etat.affiche || etat.affiche.cle !== cle) {
    afficherVide("Cliquez sur « Expliquer ce cycle » pour calculer l'explication du cycle " + etat.contexte.cycle + ". Le calcul prend quelques secondes.", false);
  }
}

/**
 * Calcule (ou relit en mémoire) l'explication du contexte courant avec le modèle choisi. Une seule requête à la fois :
 * toute nouvelle demande annule la précédente et avance la génération, même quand la réponse vient de la mémoire.
 * @returns {Promise<void>}
 */
export async function lancerExplication() {
  etat.contexte = lireContexte();
  el.erreur.textContent = "";
  annulerEnCours();
  afficherContexte(etat.contexte);
  if (!etat.contexte) {
    afficherVide(MESSAGE_AUCUN_MOTEUR, false);
    return;
  }
  remplirModeles(etat.contexte.origineConnue);
  const contexte = etat.contexte;
  const modele = el.modele.value;
  const cle = contexte.signature + "|" + modele;
  if (etat.cache[cle]) {
    afficher(etat.cache[cle], contexte, cle);
    return;
  }
  etat.controleur = new AbortController();
  const generation = etat.generation;
  etat.occupe = true;
  etat.cleEnCours = cle;
  el.calculer.setAttribute("aria-disabled", "true");
  el.chargement.textContent = "Calcul de l'explication…";
  const demande = Object.assign({}, contexte.demande);
  delete demande.seuil_alerte; // le corps de /expliquer n'a pas de seuil d'alerte
  demande.modele = modele;
  demande.nb_variables = NB_VARIABLES;
  try {
    const reponse = await expliquer(demande, etat.controleur.signal);
    etat.cache[cle] = reponse; // gardée sous SA clé, même si on ne l'affiche pas
    if (generation !== etat.generation) {
      return;
    }
    etat.occupe = false;
    etat.cleEnCours = "";
    el.chargement.textContent = "";
    el.calculer.removeAttribute("aria-disabled");
    afficher(reponse, contexte, cle);
  } catch (erreur) {
    if (estAnnulation(erreur) || generation !== etat.generation) {
      return;
    }
    etat.occupe = false;
    etat.cleEnCours = "";
    el.chargement.textContent = "";
    el.calculer.removeAttribute("aria-disabled");
    afficherErreur(erreur);
    el.annonce.textContent = "Le calcul de l'explication a échoué : " + el.erreur.textContent;
  }
}

/**
 * Lit le classement global archivé du sous-jeu (une seule fois par sous-jeu) puis met à jour le panneau et les statuts.
 * @param {string} sousJeu Le sous-jeu expliqué.
 * @returns {Promise<void>}
 */
async function chargerClassement(sousJeu) {
  if (etat.importance[sousJeu]) {
    majClassement();
    return;
  }
  el.global.hidden = true; // pas de classement d'un AUTRE sous-jeu pendant le chargement de celui-ci
  if (etat.controleurImportance) {
    etat.controleurImportance.abort();
  }
  etat.controleurImportance = new AbortController();
  try {
    const reponse = await lireImportance(sousJeu, etat.controleurImportance.signal);
    etat.importance[sousJeu] = reponse;
    majClassement();
    majLimites();
    majStatuts();
  } catch (erreur) {
    if (estAnnulation(erreur)) {
      return;
    }
    el.global.hidden = true;
    afficherErreur(erreur);
  }
}

/**
 * Affiche une réponse de /expliquer : cascade, tableau, bande des cycles, encadré de méthode, classement global, statuts.
 * La réponse n'est affichée que si sa clé est celle du contexte et du modèle choisis MAINTENANT (voir l'en-tête du fichier).
 * @param {Object} reponse La réponse de /expliquer (un seul modèle).
 * @param {Object} contexte Le contexte de SA requête.
 * @param {string} cle La clé de SA requête.
 * @returns {void}
 */
function afficher(reponse, contexte, cle) {
  if (cle !== cleCourante()) {
    return; // le contexte ou le modèle a changé depuis cette requête : ne jamais afficher un résultat périmé
  }
  const modele = reponse.modeles[0];
  etat.affiche = { cle: cle, contexte: contexte, reponse: reponse };
  if (!modele.disponible) {
    afficherVide(modele.message, true);
    etat.affiche = { cle: cle, contexte: contexte, reponse: reponse };
    majStatuts();
    return;
  }
  el.videBloc.hidden = true;
  el.resultat.hidden = false;
  el.titre.textContent = modele.nom + " prédit " + fr(modele.prediction_affichee, 1) + " cycles au cycle " + reponse.cycle_final;
  majNoteSortieBrute(modele);
  majAvertissements(reponse);
  dessinerCascadeEtTableau(modele, reponse);
  majMethode(modele);
  majLimites();
  chargerClassement(reponse.sous_jeu);
  majStatuts();
  annoncer(modele);
}

/**
 * Écrit la note « sortie brute » seulement quand elle est vraie : quand au moins une sortie est négative et ramenée à 0 avant
 * la moyenne (ensemble de réseaux), ou quand la sortie d'un modèle seul est négative. La cascade explique toujours la sortie brute.
 * @param {Object} modele Le modèle expliqué (réponse de /expliquer).
 * @returns {void}
 */
function majNoteSortieBrute(modele) {
  let texte = "";
  if (modele.sorties_reseaux) {
    let negatifs = 0;
    for (let i = 0; i < modele.sorties_reseaux.length; i++) {
      if (modele.sorties_reseaux[i] < 0) {
        negatifs = negatifs + 1;
      }
    }
    const total = modele.sorties_reseaux.length;
    if (negatifs > 0 && total > 1) {
      texte = "Moyenne des " + total + " réseaux, chaque sortie négative ramenée à 0 (" + negatifs + " réseau(x) sur " + total + " ici) : la prédiction affichée (" + fr(modele.prediction_affichee, 1) + " cycles) diffère de la moyenne des sorties brutes (" + fr(modele.prediction_modele, 1) + " cycles), que la cascade explique.";
    } else if (negatifs > 0) {
      texte = "Sortie négative ramenée à 0 : la prédiction affichée (" + fr(modele.prediction_affichee, 1) + " cycles) diffère de la sortie brute (" + fr(modele.prediction_modele, 1) + " cycles), que la cascade explique.";
    }
  } else if (modele.prediction_modele < 0) {
    texte = "Sortie négative ramenée à 0 : la prédiction affichée (" + fr(modele.prediction_affichee, 1) + " cycles) diffère de la sortie brute (" + fr(modele.prediction_modele, 1) + " cycles), que la cascade explique.";
  }
  el.brut.hidden = texte === "";
  el.brut.textContent = texte;
}

/**
 * Montre, au-dessus de la cascade, les avertissements de l'API (les mêmes que /predire) et la fiabilité du suivi.
 * @param {Object} reponse La réponse de /expliquer.
 * @returns {void}
 */
function majAvertissements(reponse) {
  const fiabilite = reponse.fiabilite;
  el.fiabilite.hidden = !(fiabilite && !fiabilite.fiable);
  if (fiabilite && !fiabilite.fiable) {
    el.fiabilite.textContent = "Suivi peu fiable : " + fiabilite.nb_vols + " vols observés, au moins " + fiabilite.nb_vols_min + " sont demandés. L'explication décrit ce que le modèle fait de ces mesures, sans plus de garantie.";
  }
  vider(el.listeAvertissements);
  for (let i = 0; i < reponse.avertissements.length; i++) {
    el.listeAvertissements.appendChild(creer("li", "", reponse.avertissements[i]));
  }
  el.avertissements.hidden = reponse.avertissements.length === 0;
}

/**
 * Dessine la cascade et son tableau de données équivalent (le <details> garde son état ouvert ou fermé), et la bande
 * des cycles récents (avec son tableau) pour un réseau.
 * @param {Object} modele Le modèle expliqué (réponse de /expliquer).
 * @param {Object} reponse La réponse complète.
 * @returns {void}
 */
function dessinerCascadeEtTableau(modele, reponse) {
  const cascade = calculerCascade({
    reference: modele.reference, contributions: modele.contributions, autres: modele.autres, prediction: modele.prediction_modele,
  });
  let largeur = el.cascade.clientWidth;
  if (!largeur) {
    largeur = 640;
  }
  let titreAxe = "RUL prédite (cycles)";
  if (cascade.axeCoupe) {
    titreAxe = "RUL prédite (cycles), axe coupé : il ne part pas de 0";
  }
  let complementDescription = "";
  if (cascade.axeCoupe) {
    complementDescription = " L'axe ne part pas de zéro : les barres de référence et de prédiction sont coupées à gauche.";
  }
  const description = "Cascade horizontale : on part de la référence (" + fr(modele.reference, 1) + " cycles), chaque capteur allonge ou raccourcit la RUL prédite, puis on arrive à la prédiction du modèle (" + fr(modele.prediction_modele, 1) + " cycles)." + complementDescription + " Les mêmes valeurs sont dans le tableau sous le graphique.";
  vider(el.cascade);
  el.cascade.appendChild(dessinerCascade({
    titre: "Contributions des capteurs à la RUL prédite, " + modele.nom, description: description, largeur: largeur,
    cascade: cascade, titreX: titreAxe,
  }));

  const lignes = [];
  for (let i = 0; i < cascade.lignes.length; i++) {
    const ligne = cascade.lignes[i];
    let effet = "";
    let valeur = fr(ligne.valeur, 2);
    if (ligne.type === "contribution" || ligne.type === "autres") {
      effet = sensEcrit(ligne.valeur) + " la RUL prédite";
      valeur = frSigne(ligne.valeur, 2);
    }
    let libelle = ligne.libelle;
    if (ligne.type === "reference") {
      libelle = "Référence : " + modele.reference_libelle;
    }
    lignes.push([libelle, valeur, effet, fr(ligne.fin, 2)]);
  }
  vider(el.tableau);
  el.tableau.appendChild(creerTableau("Cascade d'explication de " + modele.nom, ["Variable", "Contribution (cycles)", "Effet", "Cumul (cycles)"], lignes));

  // bande des cycles récents : réseaux seulement
  if (modele.par_pas_de_fenetre) {
    el.fenetreBloc.hidden = false;
    let largeurBande = el.fenetre.clientWidth;
    if (!largeurBande) {
      largeurBande = 640;
    }
    vider(el.fenetre);
    el.fenetre.appendChild(dessinerBandeFenetre({
      titre: "Contribution de chaque cycle de la fenêtre du réseau",
      description: "Une barre par cycle récent, du cycle " + modele.cycles_fenetre[0] + " au cycle " + modele.cycles_fenetre[modele.cycles_fenetre.length - 1] + " : vers le haut le cycle allonge la RUL prédite, vers le bas il la raccourcit. Les mêmes valeurs sont dans le tableau.",
      largeur: largeurBande, cycles: modele.cycles_fenetre, valeurs: modele.par_pas_de_fenetre,
    }));
    const lignesBande = [];
    for (let i = 0; i < modele.par_pas_de_fenetre.length; i++) {
      lignesBande.push([String(modele.cycles_fenetre[i]), frSigne(modele.par_pas_de_fenetre[i], 2), sensEcrit(modele.par_pas_de_fenetre[i])]);
    }
    vider(el.fenetreTableau);
    el.fenetreTableau.appendChild(creerTableau("Contribution de chaque cycle de la fenêtre (cycles)", ["Cycle", "Contribution (cycles)", "Effet"], lignesBande));
  } else {
    el.fenetreBloc.hidden = true;
  }
}

/**
 * Écrit l'encadré de méthode : de quelle méthode il s'agit, la référence, et l'écart de contrôle mesuré avec le seuil du test.
 * « Vérifiée » n'est écrit que si l'écart est sous le seuil ; au-dessus, on dit « approchée » et de combien.
 * @param {Object} modele Le modèle expliqué.
 * @returns {void}
 */
function majMethode(modele) {
  if (modele.methode === "gradients_integres") {
    let ensemble = "Un seul réseau (le CNN 1D n'est pas un ensemble).";
    if (modele.nb_reseaux > 1) {
      ensemble = "L'ensemble de " + modele.nb_reseaux + " réseaux est moyenné.";
    }
    el.methodeTexte.textContent = "Gradients intégrés : ce ne sont pas des valeurs SHAP. Référence : moteur neuf moyen du jeu d'entraînement (sortie du réseau pour lui : " + fr(modele.reference, 1) + " cycles). " + ensemble;
    if (modele.ecart_controle <= SEUIL_COMPLETUDE) {
      el.controle.textContent = "Complétude vérifiée : écart " + fr(modele.ecart_controle, 4) + " cycle, sous le seuil du test de " + fr(SEUIL_COMPLETUDE, 2) + " cycle (" + modele.nb_pas + " pas).";
    } else {
      el.controle.textContent = "Complétude approchée : écart " + fr(modele.ecart_controle, 3) + " cycle, au-dessus du seuil du test de " + fr(SEUIL_COMPLETUDE, 2) + " cycle (" + modele.nb_pas + " pas). Les contributions sont exactes à cet écart près.";
    }
  } else {
    el.methodeTexte.textContent = "Valeurs de Shapley exactes des arbres (TreeSHAP, calculées par XGBoost / LightGBM). Référence : valeur de base du modèle (" + fr(modele.reference, 1) + " cycles), c'est-à-dire la RUL qu'il prédirait sans rien savoir du moteur.";
    if (modele.ecart_controle <= SEUIL_ADDITIVITE) {
      el.controle.textContent = "Additivité vérifiée : écart " + fr(modele.ecart_controle, 5) + " cycle (référence plus somme des contributions comparée à la sortie du modèle).";
    } else {
      el.controle.textContent = "Additivité approchée : écart " + fr(modele.ecart_controle, 4) + " cycle, au-dessus du seuil de " + fr(SEUIL_ADDITIVITE, 3) + " cycle.";
    }
  }
  el.duree.textContent = "Calcul de cette explication : " + fr(modele.duree_ms, 0) + " ms (l'API l'a calculée à la demande, à partir des seules mesures reçues).";
}

/**
 * Écrit la phrase sur l'âge du moteur À PARTIR DES CHIFFRES DU SOUS-JEU affiché (archive conditions.json, LSTM) : « souvent »
 * seulement si l'attribution de l'âge est positive pour plus de la moitié des moteurs, une formulation neutre sinon.
 * @param {Object} importance La réponse de la route d'importance du sous-jeu.
 * @returns {string} La phrase.
 */
function phraseAge(importance) {
  const age = importance.age_du_moteur;
  const part = age.nb_moteurs_positifs / age.nb_moteurs;
  const chiffres = "Sur les " + age.nb_moteurs + " moteurs de test de " + importance.sous_jeu + ", l'attribution de l'âge du moteur (LSTM) est positive pour " + age.nb_moteurs_positifs + " moteurs (" + fr(100 * part, 0) + " %), " + frSigne(age.moyenne_age, 1) + " cycles en moyenne, alors que les capteurs totalisent " + frSigne(age.moyenne_somme_capteurs, 1) + " cycles en moyenne";
  if (part > 0.5) {
    return "L'âge du moteur compense souvent les capteurs : " + chiffres + ". Ce n'est pas un signe d'usure.";
  }
  return chiffres + ". L'âge se combine avec les capteurs ; ce n'est pas un signe d'usure.";
}

/**
 * Écrit la liste des limites. La phrase sur l'âge (LSTM seulement : aucun classement archivé du CNN 1D) vient de l'archive du
 * classement global et n'apparaît qu'une fois celle-ci lue.
 * @returns {void}
 */
function majLimites() {
  if (!etat.affiche || !etat.affiche.reponse.modeles[0].disponible) {
    return;
  }
  const reponse = etat.affiche.reponse;
  const modele = reponse.modeles[0];
  vider(el.limites);
  el.limites.appendChild(creer("li", "", "Le résultat dépend de la référence : avec un autre point de départ, les contributions changent."));
  el.limites.appendChild(creer("li", "", "Il dit ce que le modèle utilise, pas la cause physique de la panne : deux capteurs qui dérivent ensemble se partagent la contribution."));
  const importance = etat.importance[reponse.sous_jeu];
  if (modele.cle === "lstm" && importance && importance.age_du_moteur) {
    el.limites.appendChild(creer("li", "", phraseAge(importance)));
  }
}

/**
 * Met à jour la ligne « Statut des éléments montrés » : l'explication (réelle) et le classement (préenregistré).
 * @returns {void}
 */
function majStatuts() {
  const elements = [];
  if (etat.affiche) {
    const reponse = etat.affiche.reponse;
    for (let i = 0; i < reponse.statuts.length; i++) {
      elements.push(reponse.statuts[i]);
    }
    const importance = etat.importance[reponse.sous_jeu];
    if (importance && reponse.modeles[0].disponible) {
      for (let i = 0; i < importance.statuts.length; i++) {
        elements.push(importance.statuts[i]);
      }
    }
  }
  afficherStatuts(el.statuts, elements);
}

/**
 * Annonce le résultat aux lecteurs d'écran : le capteur le plus fort et son effet.
 * @param {Object} modele Le modèle expliqué.
 * @returns {void}
 */
function annoncer(modele) {
  let texte = "Explication calculée : " + modele.nom + " prédit " + fr(modele.prediction_affichee, 1) + " cycles.";
  if (modele.contributions.length > 0) {
    const premiere = modele.contributions[0];
    texte = texte + " Contribution la plus forte : " + premiere.capteur + ", " + frSigne(premiere.contribution, 1) + " cycles, elle " + sensEcrit(premiere.contribution) + " la RUL prédite.";
  }
  el.annonce.textContent = texte;
}

/**
 * Met à jour le panneau « Classement global (préenregistré) » pour le modèle affiché : barres signées de la contribution
 * moyenne des capteurs les mieux classés, tableau complet dans un <details>.
 * @returns {void}
 */
function majClassement() {
  if (!etat.affiche || !etat.affiche.reponse.modeles[0].disponible) {
    el.global.hidden = true;
    return;
  }
  const reponse = etat.affiche.reponse;
  const modele = reponse.modeles[0];
  const importance = etat.importance[reponse.sous_jeu];
  if (!importance) {
    return;
  }
  let entree = null;
  const liste = importance.modes[reponse.mode];
  if (liste) {
    for (let i = 0; i < liste.length; i++) {
      if (liste[i].cle === modele.cle) {
        entree = liste[i];
      }
    }
  }
  el.global.hidden = false;
  vider(el.globalGraphique);
  vider(el.globalTableau);
  if (!entree) {
    el.globalIntro.textContent = "Pas de classement archivé pour " + modele.nom + " sur " + reponse.sous_jeu + ".";
    return;
  }
  el.globalIntro.textContent = "Moyenne, sur les " + entree.nb_moteurs + " moteurs de test de " + reponse.sous_jeu + ", de la contribution de chaque capteur à la prédiction du dernier cycle (barre : contribution moyenne signée ; rang : par importance, moyenne de la valeur absolue). Référence de ce modèle : " + fr(entree.reference, 1) + " cycles. Les références diffèrent selon la méthode (moteur neuf moyen pour les réseaux, valeur de base pour les arbres) : ne comparez pas les panneaux chiffre à chiffre.";
  const barres = [];
  const lignes = [];
  for (let i = 0; i < entree.lignes.length; i++) {
    const ligne = entree.lignes[i];
    let nom = ligne.capteur;
    if (ligne.capteur === "time_cycles") {
      nom = "âge du moteur";
    }
    if (i < NB_LIGNES_CLASSEMENT) {
      barres.push({ nom: ligne.rang + ". " + nom, valeur: ligne.contribution_moyenne, texte: frSigne(ligne.contribution_moyenne, 1) + " (importance " + fr(ligne.importance, 1) + ")" });
    }
    lignes.push([String(ligne.rang), ligne.libelle, fr(ligne.importance, 2), frSigne(ligne.contribution_moyenne, 2), fr(100 * ligne.part_moteurs_positifs, 0) + " %"]);
  }
  let largeur = el.globalGraphique.clientWidth;
  if (!largeur) {
    largeur = 640;
  }
  el.globalGraphique.appendChild(dessinerBarresSignees({
    titre: "Classement global des capteurs, " + modele.nom + ", " + reponse.sous_jeu,
    description: "Barres signées de la contribution moyenne des " + barres.length + " capteurs les mieux classés ; les mêmes valeurs et le classement complet sont dans le tableau.",
    largeur: largeur, barres: barres,
  }));
  el.globalTableau.appendChild(creerTableau("Classement global de " + modele.nom + " sur " + reponse.sous_jeu, ["Rang", "Capteur", "Importance (cycles)", "Contribution moyenne (cycles)", "Moteurs où elle est positive"], lignes));
}

/**
 * Branche l'onglet : menu des modèles, bouton de calcul, redessin au changement de taille de la fenêtre.
 * @returns {void}
 */
export function demarrerExplication() {
  trouverElements();
  remplirModeles(true);
  afficherContexte(null);
  afficherVide(MESSAGE_AUCUN_MOTEUR, false);
  // le bouton de l'état vide renvoie vers l'onglet Diagnostic (principal.js écoute cet événement)
  el.allerDiagnostic.addEventListener("click", function () {
    document.dispatchEvent(new CustomEvent("aero:ouvrir-onglet", { detail: { onglet: "suivi" } }));
  });
  el.modele.addEventListener("change", lancerExplication); // changer de modèle est une demande de la personne
  el.calculer.addEventListener("click", function () {
    if (el.calculer.getAttribute("aria-disabled") === "true") {
      return;
    }
    lancerExplication();
  });
  let minuterie = null;
  window.addEventListener("resize", function () {
    clearTimeout(minuterie);
    minuterie = setTimeout(function () {
      if (etat.affiche && !el.resultat.hidden && etat.affiche.reponse.modeles[0].disponible) {
        dessinerCascadeEtTableau(etat.affiche.reponse.modeles[0], etat.affiche.reponse);
        majClassement();
      }
    }, 150);
  });
}
