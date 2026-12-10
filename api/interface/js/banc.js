// banc.js : l'onglet « Banc d'essai ». En un geste, il tire un moteur de test au hasard dans chacun des 4 sous-jeux NASA,
// demande à l'API la RUL de tous les modèles (un seul appel par sous-jeu, avec toutes les mesures du moteur) et compare à la
// vraie RUL, connue pour ces moteurs de test. Chaque test est enregistré en base (champ « suivi ») ; s'il ne peut pas l'être, le
// résultat est montré quand même et la fiche dit « Non enregistré ».
//
// Les calculs (tirage, écart, moyenne, regroupement des modèles) sont dans pur_banc.js, testés avec Node.
// Contrat gardé par principal.js : `demarrerBanc()` est appelée une fois au démarrage, `ouvrirBanc()` à chaque ouverture de l'onglet.

import { creer, ajouter, vider, fr, frSigne, creerTableau, creerDefile, etiqueterCellules } from "./outils.js";
import { listerMoteurs, lireMoteurTest, predire, lireModeles, ErreurApi, estAnnulation } from "./appels.js";
import { construireSuivi, construireDemande, classerAlerte, enAlerte, analyserAvertissements, raisonNonEnregistre, familleDuNom, nombreEtNom, phrasePlafond, RUL_PLAFOND, retenuActeSur, RESERVE_RETENU } from "./pur.js";
import { creerRuban, mettreAJourRuban } from "./graphiques.js";
import { afficherStatuts, creerBadgeAlerte, STATUT_REEL, STATUT_PREENREGISTRE, STATUT_SIMULE } from "./statuts.js";
import {
  SOUS_JEUX_BANC, CLE_MODELE_RETENU, SEUIL_BANC, tirerDansListe, calculerEcart, moyenneErreursAbsolues,
  regrouperModeles, rmseArchiveDuModeleRetenu, depasseLePlafond,
} from "./pur_banc.js";

// Les éléments de la page, trouvés ou créés au démarrage.
const el = {};

// Une fiche par sous-jeu : {racine, etat (texte de progression), corps, statut ("vide", "attente", "cours", "fini", "erreur", "interrompu")}.
const cartes = {};

// Le résultat de chaque sous-jeu du tirage courant : {ecart, numero, nbCycles} (absent tant que le sous-jeu n'a pas répondu).
const resultats = {};

// Le lot courant : chaque lancement (4 sous-jeux ou un seul) prend un nouveau numéro et annule le précédent.
let numeroLot = 0;
let controleur = null;

// La réponse de GET /modeles (RMSE de test archivés), lue une seule fois.
let donneesModeles = null;
let modelesEnCours = false;
let erreurModeles = "";

/**
 * Transforme une erreur attrapée en phrase en français pour la personne.
 * @param {Error} erreur L'erreur attrapée.
 * @returns {string} Le message à montrer.
 */
function messageErreur(erreur) {
  if (erreur instanceof ErreurApi) {
    return erreur.message;
  }
  return "Une erreur inattendue s'est produite dans la page.";
}

/**
 * Écrit l'état d'une fiche (une phrase de progression lue par les lecteurs d'écran) et le retient.
 * @param {string} sousJeu « FD001 » à « FD004 ».
 * @param {string} statut « attente », « cours », « fini », « erreur » ou « interrompu ».
 * @param {string} texte La phrase à afficher (vide : rien).
 * @returns {void}
 */
function poserEtat(sousJeu, statut, texte) {
  const carte = cartes[sousJeu];
  carte.statut = statut;
  carte.etat.textContent = texte;
  carte.etat.hidden = texte === "";
}

/**
 * Remet une fiche à blanc (sans résultat), avec l'état voulu.
 * @param {string} sousJeu « FD001 » à « FD004 ».
 * @param {string} statut L'état à poser (voir `poserEtat`).
 * @param {string} texte La phrase à afficher.
 * @returns {void}
 */
function reinitialiserCarte(sousJeu, statut, texte) {
  const carte = cartes[sousJeu];
  carte.racine.className = "fiche fiche-neutre banc-fiche";
  vider(carte.corps);
  delete resultats[sousJeu];
  poserEtat(sousJeu, statut, texte);
}

/**
 * Passe en « interrompu » les fiches qui attendaient ou calculaient quand un nouveau lancement les annule.
 * @returns {void}
 */
function interrompreCartesEnCours() {
  for (let i = 0; i < SOUS_JEUX_BANC.length; i++) {
    const nom = SOUS_JEUX_BANC[i].nom;
    if (cartes[nom].statut === "attente" || cartes[nom].statut === "cours") {
      poserEtat(nom, "interrompu", "Test interrompu par un nouveau lancement. Relancez ce sous-jeu pour le refaire.");
    }
  }
}

/**
 * Fabrique la ligne « Enregistré en base » ou « Non enregistré » d'une fiche, avec un bouton vers l'Historique.
 * @param {boolean} enregistre Vrai si tout le test est en base.
 * @param {string} raison Pourquoi ce n'est pas enregistré (sans effet si enregistre est vrai).
 * @param {number|null} idMoteur L'identifiant du moteur en base, ou null.
 * @returns {HTMLElement} La ligne.
 */
function creerLigneBase(enregistre, raison, idMoteur) {
  if (!enregistre) {
    return creer("p", "ligne-base ligne-base-non", "Non enregistré : " + raison + ".");
  }
  const ligne = creer("p", "ligne-base ligne-base-ok", "Enregistré en base : moteur n° " + idMoteur + ".");
  const bouton = creer("button", "bouton-discret", "Voir dans l'historique");
  bouton.type = "button";
  bouton.addEventListener("click", function () {
    document.dispatchEvent(new CustomEvent("aero:ouvrir-historique", { detail: { idMoteur: idMoteur } }));
  });
  ligne.appendChild(bouton);
  return ligne;
}

/**
 * Fabrique le tableau de tous les modèles d'un sous-jeu, en trois groupes (Deep learning, Machine learning, Référence sans apprentissage).
 * Colonnes : RUL prédite, écart à la vraie RUL, alerte (classée avec la vraie RUL). Les modèles absents du serveur ont
 * une ligne « non déployé ».
 * @param {string} sousJeu Le sous-jeu (pour la légende).
 * @param {Object} reponse La réponse de /predire.
 * @param {number} vraie La vraie RUL au dernier cycle.
 * @returns {HTMLElement} Le tableau, dans un conteneur qui défile si besoin.
 */
function creerTableauModeles(sousJeu, reponse, vraie) {
  const conteneur = creerDefile("Tableau de tous les modèles sur " + sousJeu, "defile-libre");
  const tableau = creer("table", "tableau tableau-modeles tableau-empile");
  tableau.appendChild(creer("caption", "", "Tous les modèles sur " + sousJeu + " : RUL prédite et écart à la vraie RUL, en cycles, puis alerte"));
  const tete = creer("thead");
  const ligneTete = creer("tr");
  const entetes = ["Modèle", "RUL prédite", "Écart", "Alerte"];
  for (let i = 0; i < entetes.length; i++) {
    const cellule = creer("th", "", entetes[i]);
    cellule.setAttribute("scope", "col");
    if (i === 3) {
      cellule.className = "cellule-texte"; // la colonne Alerte (badge) s'aligne à gauche comme ses cellules
    }
    ligneTete.appendChild(cellule);
  }
  tete.appendChild(ligneTete);
  tableau.appendChild(tete);

  const corps = creer("tbody");
  const analyse = analyserAvertissements(reponse.avertissements);
  const groupes = regrouperModeles(reponse.modeles);
  for (let g = 0; g < groupes.length; g++) {
    // la ligne de titre du groupe
    const ligneGroupe = creer("tr", "groupe-modeles");
    const titreGroupe = creer("th", "", groupes[g].titre);
    titreGroupe.setAttribute("colspan", "4");
    titreGroupe.setAttribute("scope", "rowgroup");
    ligneGroupe.appendChild(titreGroupe);
    corps.appendChild(ligneGroupe);
    let nbLignes = 0;

    // les modèles présents dans la réponse
    for (let i = 0; i < groupes[g].cles.length; i++) {
      const cle = groupes[g].cles[i];
      const modele = reponse.modeles[cle];
      const alerte = enAlerte(modele.rul, SEUIL_BANC);
      let classe = "";
      const nom = creer("span", "nom-modele");
      nom.appendChild(creer("span", "", modele.nom));
      if (cle === CLE_MODELE_RETENU) {
        classe = "ligne-retenue";
        let motBadge = "retenu";
        if (!retenuActeSur(sousJeu)) {
          motBadge = "mis en avant"; // décision de l'équipe attendue sur ce sous-jeu
        }
        nom.appendChild(creer("span", "badge badge-retenu", motBadge));
      }
      const ligne = creer("tr", classe);
      const celluleNom = creer("th");
      celluleNom.setAttribute("scope", "row");
      celluleNom.appendChild(nom);
      const celluleAlerte = creer("td", "cellule-texte");
      celluleAlerte.appendChild(creerBadgeAlerte(classerAlerte(alerte, vraie, SEUIL_BANC)));
      ajouter(ligne, [
        celluleNom,
        creer("td", "", fr(modele.rul, 1)),
        creer("td", "", frSigne(calculerEcart(modele.rul, vraie), 1)),
        celluleAlerte,
      ]);
      corps.appendChild(ligne);
      nbLignes = nbLignes + 1;
    }

    // les modèles absents de ce serveur : une ligne discrète
    for (let i = 0; i < analyse.indisponibles.length; i++) {
      if (familleDuNom(analyse.indisponibles[i].nom) !== groupes[g].famille) {
        continue;
      }
      const ligneAbsente = creer("tr", "ligne-absente");
      const celluleNom = creer("th", "", analyse.indisponibles[i].nom);
      celluleNom.setAttribute("scope", "row");
      const celluleTexte = creer("td", "cellule-texte", "non déployé sur ce serveur");
      celluleTexte.setAttribute("colspan", "3");
      ajouter(ligneAbsente, [celluleNom, celluleTexte]);
      corps.appendChild(ligneAbsente);
      nbLignes = nbLignes + 1;
    }

    // un groupe vide le dit au lieu de rester sans ligne
    if (nbLignes === 0) {
      const ligneVide = creer("tr", "ligne-absente");
      const celluleVide = creer("td", "cellule-texte", "Aucun modèle de ce groupe n'est disponible sur ce serveur.");
      celluleVide.setAttribute("colspan", "4");
      ligneVide.appendChild(celluleVide);
      corps.appendChild(ligneVide);
    }
  }
  tableau.appendChild(corps);
  etiqueterCellules(tableau);
  conteneur.appendChild(tableau);
  return conteneur;
}

/**
 * Fabrique une paire « nom : valeur » de la fiche (vraie RUL, écart, alerte).
 * @param {string} nom Le nom du fait.
 * @param {HTMLElement|string} valeur Un texte ou un élément (badge).
 * @returns {HTMLElement} La paire.
 */
function creerFait(nom, valeur) {
  const fait = creer("div", "banc-fait");
  fait.appendChild(creer("span", "banc-fait-nom", nom));
  const cellule = creer("span", "banc-fait-valeur");
  if (typeof valeur === "string") {
    cellule.textContent = valeur;
  } else {
    cellule.appendChild(valeur);
  }
  fait.appendChild(cellule);
  return fait;
}

/**
 * Dessine le résultat d'un sous-jeu dans sa fiche : grand chiffre du modèle retenu, vraie RUL, écart, alerte, mini ruban,
 * tableau de tous les modèles, ligne d'enregistrement en base.
 * @param {string} sousJeu « FD001 » à « FD004 ».
 * @param {Object} moteur La réponse de GET /moteurs-test/{sous_jeu}/{numero}.
 * @param {number} numero Le numéro du moteur tiré.
 * @param {Object} reponse La réponse de /predire.
 * @param {Object} base {enregistre (booléen), raison (texte)} : ce qui est en base.
 * @returns {number|null} L'écart signé du modèle retenu, ou null s'il n'a pas répondu.
 */
function dessinerResultat(sousJeu, moteur, numero, reponse, base) {
  const carte = cartes[sousJeu];
  const vraie = moteur.rul_vraie_dernier_cycle;
  const retenu = reponse.modeles[CLE_MODELE_RETENU];
  vider(carte.corps);
  carte.corps.appendChild(creer("p", "note", "Moteur n° " + numero + ", " + moteur.nb_cycles + " cycles de mesures reçus."));

  let ecart = null;
  if (retenu) {
    const alerte = enAlerte(retenu.rul, SEUIL_BANC);
    ecart = calculerEcart(retenu.rul, vraie);
    if (alerte) {
      carte.racine.className = "fiche fiche-alerte banc-fiche";
    } else {
      carte.racine.className = "fiche fiche-ok banc-fiche";
    }

    // le grand chiffre du modèle retenu
    const chiffre = creer("p", "banc-chiffre");
    ajouter(chiffre, [creer("span", "rul-valeur", fr(retenu.rul, 1)), creer("span", "rul-unite", " cycles")]);
    carte.corps.appendChild(chiffre);
    let statutModele = "modèle retenu";
    if (!retenuActeSur(sousJeu)) {
      statutModele = "modèle mis en avant, décision de l'équipe attendue sur " + sousJeu;
    }
    carte.corps.appendChild(creer("p", "note", "RUL prédite par " + retenu.nom + ", " + statutModele));

    // vraie RUL, écart, alerte
    const faits = creer("div", "banc-faits");
    ajouter(faits, [
      creerFait("Vraie RUL", fr(vraie, 1) + " cycles"),
      creerFait("Écart (prédite moins vraie)", frSigne(ecart, 1) + " cycles"),
      creerFait("Alerte", creerBadgeAlerte(classerAlerte(alerte, vraie, SEUIL_BANC))),
    ]);
    carte.corps.appendChild(faits);

    // le mini ruban de potentiel (mis à jour AVANT d'entrer dans la page : les repères n'ont rien à animer)
    const ruban = creerRuban();
    let bas = null;
    let haut = null;
    if (retenu.intervalle) {
      bas = retenu.intervalle.bas;
      haut = retenu.intervalle.haut;
    }
    mettreAJourRuban(ruban, { rul: retenu.rul, bas: bas, haut: haut, seuil: SEUIL_BANC, alerte: alerte, vraie: vraie });
    carte.corps.appendChild(ruban.element);

    if (depasseLePlafond(vraie, RUL_PLAFOND)) {
      // la part du plafond dans l'écart est calculée, jamais supposée (même phrase que dans le Diagnostic)
      carte.corps.appendChild(creer("p", "notice notice-info", phrasePlafond(retenu.rul, vraie, RUL_PLAFOND, fr)));
    }
  } else {
    // le modèle retenu manque sur ce serveur : pas de verdict, mais les autres modèles sont montrés
    carte.racine.className = "fiche fiche-neutre banc-fiche";
    carte.corps.appendChild(creer("p", "notice notice-avertissement", "Le modèle retenu (ensemble de 5 LSTM) n'est pas disponible sur ce serveur : pas de verdict pour ce sous-jeu. Les autres modèles sont montrés dans le tableau."));
  }

  carte.corps.appendChild(creerTableauModeles(sousJeu, reponse, vraie));
  carte.corps.appendChild(creerLigneBase(base.enregistre, base.raison, reponse.id_moteur));
  return ecart;
}

/**
 * Envoie la demande de prédiction d'un moteur avec « suivi » ; sur un 409 (un cycle déjà en base avec d'autres valeurs), refait
 * l'appel sans « suivi » : le résultat est montré quand même, et la raison de la non-écriture est rendue.
 * @param {Object} demande Le corps de /predire (reçoit le champ « suivi »).
 * @param {Object} suivi {origine, reference} : l'identité du moteur en base.
 * @param {AbortSignal} signal Pour annuler l'appel.
 * @returns {Promise<Object>} {reponse, enregistre, raison}.
 */
async function predireAvecSuivi(demande, suivi, signal) {
  demande.suivi = suivi;
  try {
    const reponse = await predire(demande, signal);
    if (reponse.enregistre) {
      return { reponse: reponse, enregistre: true, raison: "" };
    }
    return { reponse: reponse, enregistre: false, raison: raisonNonEnregistre(reponse) };
  } catch (erreur) {
    if (!(erreur instanceof ErreurApi) || erreur.statut !== 409) {
      throw erreur;
    }
    // 409 : on refait le calcul sans « suivi », pour montrer le résultat
    delete demande.suivi;
    const reponseSansSuivi = await predire(demande, signal);
    // le message de l'API finit par un point et commence par une majuscule : creerLigneBase écrit « Non enregistré : » devant et « . » derrière
    let raisonConflit = erreur.message.replace(/[. ]+$/, "");
    raisonConflit = raisonConflit.charAt(0).toLowerCase() + raisonConflit.slice(1);
    return { reponse: reponseSansSuivi, enregistre: false, raison: raisonConflit };
  }
}

/**
 * Teste un sous-jeu : tire un moteur, lit ses mesures, calcule tous les modèles, dessine la fiche. Si un nouveau lancement
 * a pris la main entre-temps (autre numéro de lot), la fiche n'est pas touchée.
 * @param {string} sousJeu « FD001 » à « FD004 ».
 * @param {AbortSignal} signal Pour annuler les appels.
 * @param {number} lot Le numéro du lot qui lance ce test.
 * @returns {Promise<boolean>} Vrai si le sous-jeu a répondu.
 */
async function testerSousJeu(sousJeu, signal, lot) {
  try {
    poserEtat(sousJeu, "cours", "En cours : tirage d'un moteur de test au hasard…");
    const liste = await listerMoteurs(sousJeu, signal);
    if (lot !== numeroLot) {
      return false;
    }
    const numero = tirerDansListe(liste.moteurs, Math.random);
    if (numero === null) {
      throw new ErreurApi("Aucun moteur de test n'est disponible pour " + sousJeu + ".", 0);
    }

    poserEtat(sousJeu, "cours", "En cours : lecture des mesures du moteur n° " + numero + "…");
    const moteur = await lireMoteurTest(sousJeu, numero, signal);
    if (lot !== numeroLot) {
      return false;
    }

    poserEtat(sousJeu, "cours", "En cours : calcul des modèles sur " + moteur.nb_cycles + " cycles…");
    const demande = construireDemande({
      source: "test", lignes: moteur.mesures, entete: "", n: moteur.mesures.length,
      sousJeu: sousJeu, origineConnue: true, seuil: SEUIL_BANC,
    });
    const suivi = construireSuivi({ source: "test", sousJeu: sousJeu, numero: numero, empreinteFichier: "", origineConnue: true, debut: 1 });
    const resultat = await predireAvecSuivi(demande, suivi, signal);
    if (lot !== numeroLot) {
      return false;
    }

    const ecart = dessinerResultat(sousJeu, moteur, numero, resultat.reponse, resultat);
    poserEtat(sousJeu, "fini", "");
    if (ecart !== null) {
      resultats[sousJeu] = { ecart: ecart, numero: numero, nbCycles: moteur.nb_cycles };
    }
    majBilan();
    return true;
  } catch (erreur) {
    if (estAnnulation(erreur) || lot !== numeroLot) {
      return false;
    }
    const carte = cartes[sousJeu];
    carte.racine.className = "fiche fiche-neutre banc-fiche";
    vider(carte.corps);
    const notice = creer("div", "notice notice-erreur");
    notice.setAttribute("role", "alert");
    ajouter(notice, [
      creer("p", "notice-titre", "Ce sous-jeu n'a pas pu être testé."),
      creer("p", "", messageErreur(erreur) + " Relancez ce sous-jeu avec le bouton « Relancer ce sous-jeu »."),
    ]);
    carte.corps.appendChild(notice);
    poserEtat(sousJeu, "erreur", "");
    majBilan();
    return false;
  }
}

/**
 * Prend la main : annule le lot en cours, passe ses fiches inachevées en « interrompu » et ouvre un nouveau lot.
 * @returns {number} Le numéro du nouveau lot.
 */
function demarrerLot() {
  numeroLot = numeroLot + 1;
  if (controleur) {
    controleur.abort();
  }
  interrompreCartesEnCours();
  controleur = new AbortController();
  return numeroLot;
}

/**
 * Affiche la zone des résultats et cache l'écran vide.
 * @returns {void}
 */
function montrerResultats() {
  el.vide.hidden = true;
  el.resultats.hidden = false;
}

/**
 * Écrit le message global de progression du lot (sous les boutons).
 * @param {string} texte La phrase.
 * @returns {void}
 */
function poserProgression(texte) {
  el.progression.textContent = texte;
}

/**
 * Lance le test sur les 4 sous-jeux, l'un après l'autre (le serveur calcule sous verrou : pas de calculs en parallèle).
 * @returns {Promise<void>}
 */
async function lancerTout() {
  const lot = demarrerLot();
  const signal = controleur.signal;
  montrerResultats();
  for (let i = 0; i < SOUS_JEUX_BANC.length; i++) {
    reinitialiserCarte(SOUS_JEUX_BANC[i].nom, "attente", "En attente de son tour.");
  }
  majBilan();
  chargerModeles();
  let reussis = 0;
  for (let i = 0; i < SOUS_JEUX_BANC.length; i++) {
    if (lot !== numeroLot) {
      return;
    }
    poserProgression("Test en cours : " + SOUS_JEUX_BANC[i].nom + " (" + (i + 1) + " sur " + SOUS_JEUX_BANC.length + ").");
    const ok = await testerSousJeu(SOUS_JEUX_BANC[i].nom, signal, lot);
    if (ok) {
      reussis = reussis + 1;
    }
  }
  if (lot !== numeroLot) {
    return;
  }
  if (reussis === SOUS_JEUX_BANC.length) {
    poserProgression("Test terminé : les 4 sous-jeux ont répondu.");
  } else {
    poserProgression("Test terminé : " + reussis + " sous-jeu(x) sur " + SOUS_JEUX_BANC.length + " ont répondu. Relancez les autres un par un.");
  }
}

/**
 * Relance un seul sous-jeu (celui du menu) avec un nouveau moteur tiré au hasard. Les autres fiches gardent leur résultat,
 * sauf celles qui étaient encore en attente : elles passent en « interrompu ».
 * @returns {Promise<void>}
 */
async function lancerUn() {
  const sousJeu = el.choix.value;
  const lot = demarrerLot();
  const signal = controleur.signal;
  montrerResultats();
  reinitialiserCarte(sousJeu, "cours", "En cours : tirage d'un moteur de test au hasard…");
  majBilan();
  chargerModeles();
  poserProgression("Test en cours : " + sousJeu + " seul.");
  const ok = await testerSousJeu(sousJeu, signal, lot);
  if (lot !== numeroLot) {
    return;
  }
  if (ok) {
    poserProgression("Test terminé : " + sousJeu + " a répondu avec un nouveau moteur.");
  } else {
    poserProgression("Test terminé : " + sousJeu + " n'a pas répondu.");
  }
}

/**
 * Lit GET /modeles une seule fois (RMSE de test archivés) puis redessine le bilan. Un échec est retenu pour être dit dans le
 * bilan ; une nouvelle ouverture de l'onglet réessaie.
 * @returns {Promise<void>}
 */
async function chargerModeles() {
  if (donneesModeles !== null || modelesEnCours) {
    return;
  }
  modelesEnCours = true;
  try {
    donneesModeles = await lireModeles();
    erreurModeles = "";
  } catch (erreur) {
    erreurModeles = messageErreur(erreur);
  }
  modelesEnCours = false;
  majBilan();
}

/**
 * Redessine le bilan du tirage : l'erreur absolue moyenne du modèle retenu sur les moteurs tirés (PAS une mesure de
 * performance) et, à côté, le RMSE de test archivé du modèle retenu pour chaque sous-jeu (la mesure de référence).
 * @returns {void}
 */
function majBilan() {
  vider(el.bilan);

  // à gauche : le tirage
  const ecarts = [];
  for (let i = 0; i < SOUS_JEUX_BANC.length; i++) {
    const un = resultats[SOUS_JEUX_BANC[i].nom];
    if (un) {
      ecarts.push(un.ecart);
    }
  }
  const moyenne = moyenneErreursAbsolues(ecarts);
  const ficheTirage = creer("section", "fiche fiche-neutre banc-bilan-fiche");
  ficheTirage.appendChild(creer("h3", "fiche-titre", "Ce tirage"));
  if (moyenne === null) {
    ficheTirage.appendChild(creer("p", "intro", "Le bilan apparaît dès qu'un sous-jeu a répondu."));
  } else {
    const chiffre = creer("p", "banc-chiffre");
    ajouter(chiffre, [creer("span", "banc-chiffre-moyen", fr(moyenne, 1)), creer("span", "rul-unite", " cycles")]);
    ficheTirage.appendChild(chiffre);
    let sujet = "moteurs tirés";
    if (ecarts.length === 1) {
      sujet = "moteur tiré";
    }
    ficheTirage.appendChild(creer("p", "intro", "Erreur absolue moyenne de l'ensemble de 5 LSTM sur " + ecarts.length + " " + sujet + " au hasard (au plus un par sous-jeu)."));
    ficheTirage.appendChild(creer("p", "notice notice-avertissement", "Ce n'est pas une mesure de performance : c'est le résultat de ce tirage, sur " + nombreEtNom(ecarts.length, "moteur", "moteurs") + ". Un autre tirage donnera un autre chiffre."));
  }

  // à droite : la mesure de référence, sous-jeu par sous-jeu
  const ficheReference = creer("section", "fiche fiche-neutre banc-bilan-fiche");
  ficheReference.appendChild(creer("h3", "fiche-titre", "Mesure de référence"));
  ficheReference.appendChild(creer("p", "intro", "RMSE de test archivé de l'ensemble de 5 LSTM : l'erreur typique mesurée sur tous les moteurs de test de chaque sous-jeu. C'est la mesure de référence de ce modèle."));
  ficheReference.appendChild(creer("p", "note", RESERVE_RETENU));
  if (erreurModeles !== "") {
    const notice = creer("p", "notice notice-erreur", "Les RMSE de test archivés n'ont pas pu être lus : " + erreurModeles);
    notice.setAttribute("role", "alert");
    ficheReference.appendChild(notice);
  } else if (donneesModeles === null) {
    ficheReference.appendChild(creer("p", "chargement", "Lecture des RMSE de test archivés…"));
  } else {
    const lignes = [];
    for (let i = 0; i < SOUS_JEUX_BANC.length; i++) {
      const nom = SOUS_JEUX_BANC[i].nom;
      const archive = rmseArchiveDuModeleRetenu(donneesModeles, nom);
      let texteArchive = "non disponible";
      if (archive !== null) {
        texteArchive = fr(archive.rmse, 2);
      }
      let texteTirage = "pas encore tiré";
      if (resultats[nom]) {
        texteTirage = fr(Math.abs(resultats[nom].ecart), 1);
      }
      lignes.push([nom, texteArchive, texteTirage]);
    }
    ficheReference.appendChild(creerTableau(
      "RMSE de test archivé et erreur absolue du moteur tiré, par sous-jeu",
      ["Sous-jeu", "RMSE de test archivé (cycles)", "Erreur du moteur tiré (cycles)"],
      lignes
    ));
  }
  ajouter(el.bilan, [ficheTirage, ficheReference]);
}

/**
 * Fabrique une fiche vide par sous-jeu (titre, description, ligne d'état, corps) et les range dans la grille.
 * @returns {void}
 */
function construireCartes() {
  for (let i = 0; i < SOUS_JEUX_BANC.length; i++) {
    const sousJeu = SOUS_JEUX_BANC[i];
    const racine = creer("section", "fiche fiche-neutre banc-fiche");
    racine.setAttribute("aria-label", "Test de " + sousJeu.nom);
    const etat = creer("p", "banc-etat chargement");
    etat.setAttribute("role", "status");
    etat.hidden = true;
    const corps = creer("div", "banc-corps");
    ajouter(racine, [creer("h3", "fiche-titre", sousJeu.nom), creer("p", "note", sousJeu.description), etat, corps]);
    el.grille.appendChild(racine);
    cartes[sousJeu.nom] = { racine: racine, etat: etat, corps: corps, statut: "vide" };
  }
}

/**
 * Construit tout le panneau « Banc d'essai » : titre, phrase, boutons, écran vide, fiches, bilan, statuts.
 * @returns {void}
 */
function construirePanneau() {
  const panneau = document.getElementById("panneau-banc");
  vider(panneau);

  // titre et phrase d'explication
  const entete = creer("div", "panneau-entete");
  ajouter(entete, [
    creer("h2", "titre-panneau", "Banc d'essai"),
    creer("p", "intro", "On tire un moteur de test au hasard dans chacun des 4 sous-jeux NASA. Les modèles estiment sa RUL, c'est-à-dire le nombre de cycles de vol qui lui restent (1 cycle = 1 vol), à partir de ses seules mesures. On compare ensuite à la vraie RUL, connue pour ces moteurs de test."),
  ]);

  // les boutons : un principal, un secondaire avec son menu
  const actions = creer("div", "barre-actions");
  const boutonTout = creer("button", "bouton bouton-principal", "Lancer le test sur les 4 sous-jeux");
  boutonTout.type = "button";
  boutonTout.addEventListener("click", lancerTout);
  const etiquette = creer("label", "champ-ligne", "Sous-jeu à relancer");
  el.choix = creer("select");
  for (let i = 0; i < SOUS_JEUX_BANC.length; i++) {
    const option = creer("option", "", SOUS_JEUX_BANC[i].nom);
    option.value = SOUS_JEUX_BANC[i].nom;
    el.choix.appendChild(option);
  }
  etiquette.appendChild(el.choix);
  const boutonUn = creer("button", "bouton bouton-secondaire", "Relancer ce sous-jeu");
  boutonUn.type = "button";
  boutonUn.addEventListener("click", lancerUn);
  ajouter(actions, [boutonTout, etiquette, boutonUn]);

  el.progression = creer("p", "chargement banc-progression");
  el.progression.setAttribute("role", "status");

  // écran vide, avant le premier test
  el.vide = creer("div", "etat-vide");
  ajouter(el.vide, [
    creer("h3", "", "Aucun test lancé"),
    creer("p", "intro", "Lancez le test : l'application tire un moteur dans chacun des 4 sous-jeux, calcule sa RUL avec tous les modèles et la compare à la vraie RUL."),
  ]);

  // résultats : les 4 fiches puis le bilan (cachés jusqu'au premier lancement)
  el.resultats = creer("div", "banc-resultats");
  el.resultats.hidden = true;
  el.grille = creer("div", "grille banc-grille");
  el.bilan = creer("div", "grille banc-bilan");
  construireCartes();
  ajouter(el.resultats, [el.grille, el.bilan]);

  // statuts des éléments montrés, toujours visibles en bas
  el.statuts = creer("section", "statuts");
  el.statuts.setAttribute("aria-label", "Statut des éléments montrés");
  afficherStatuts(el.statuts, [
    { noms: "prédictions des modèles", statut: STATUT_REEL, source: "calculées à la demande par l'API sur le moteur tiré" },
    { noms: "enregistrement en base", statut: STATUT_REEL, source: "chaque test est écrit dans la base SQLite du serveur (onglet Historique), sauf mention « Non enregistré » sur la fiche" },
    { noms: "mesures du moteur, vraie RUL et RMSE de test archivés", statut: STATUT_PREENREGISTRE, source: "mesures et vraie RUL lues dans les fichiers du jeu de test NASA, RMSE lus dans des fichiers versionnés (docs/resultats/)" },
    { noms: "moteurs", statut: STATUT_SIMULE, source: "aucun n'est un avion réel : ce sont des moteurs simulés par la NASA" },
  ]);

  ajouter(panneau, [entete, actions, el.progression, el.vide, el.resultats, el.statuts]);
}

/**
 * Démarre l'onglet « Banc d'essai » (appelée une fois par principal.js).
 * @returns {void}
 */
export function demarrerBanc() {
  construirePanneau();
  majBilan();
}

/**
 * Appelée à chaque ouverture de l'onglet « Banc d'essai » : lit les RMSE archivés s'ils ne l'ont pas encore été.
 * @returns {void}
 */
export function ouvrirBanc() {
  chargerModeles();
}
