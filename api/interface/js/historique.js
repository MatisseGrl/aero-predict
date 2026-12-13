// historique.js : l'onglet « Historique ». Il montre ce que la base SQLite du serveur a enregistré : les moteurs suivis
// (liste), puis, au clic sur un moteur, ses prédictions par cycle et par modèle, ses alertes et la version des modèles.
//
// Le fichier est organisé ainsi :
//   1. constantes et état de la page ;
//   2. petits constructeurs (compteurs, notices, erreurs, statuts) ;
//   3. la liste des moteurs ;
//   4. le détail d'un moteur (lecture de toutes les pages, graphique, tableaux) ;
//   5. les fonctions exportées, appelées par principal.js.
//
// Les transformations de données (regroupement par modèle, dates, libellés) sont dans pur_historique.js, testées avec Node.

import { creer, vider, ajouter, fr, creerTableau, creerDefile, etiqueterCellules, creerDetails } from "./outils.js";
import { listerHistorique, lireHistorique, ErreurApi, estAnnulation } from "./appels.js";
import { dessinerCourbes, creerLegendeBascule } from "./graphiques.js";
import { afficherStatuts } from "./statuts.js";
import { nombreEtNom, CLE_MODELE_RETENU } from "./pur.js";
import {
  libelleOrigine, libelleMode, formaterDate, regrouperParModele, pointsDeBande, serieAvecBande, bornesGraphique,
  ajouterPage, pageSuivanteAttendue, seuilsEnregistres, resumerModeles, messageErreurHistorique, CYCLES_PAR_PAGE,
} from "./pur_historique.js";

// ============================================================================================================
// 1. Constantes et état
// ============================================================================================================

const LIMITE_LISTE = 100; // nombre maximal de moteurs demandés à GET /historique (maximum accepté par l'API)

// Styles des courbes : les couleurs sont des jetons de style.css (var(--...)). Le modèle retenu est en bleu balisage, épais ;
// les autres ont chacun une couleur ET un motif de tirets (jamais la couleur seule).
const STYLE_RETENU = { couleur: "var(--accent)", tirets: "", epaisseur: 4 };
const STYLES_AUTRES = [
  { couleur: "var(--courbe-1)", tirets: "8 4", epaisseur: 1.75 },
  { couleur: "var(--courbe-2)", tirets: "2 4", epaisseur: 1.75 },
  { couleur: "var(--courbe-3)", tirets: "10 3 2 3", epaisseur: 1.75 },
  { couleur: "var(--courbe-4)", tirets: "5 5", epaisseur: 1.75 },
  { couleur: "var(--courbe-5)", tirets: "14 4", epaisseur: 1.75 },
];

// L'état de l'onglet. `jeton` numérote chaque chargement : une réponse arrivée trop tard (l'utilisateur a demandé autre chose
// entretemps) est ignorée. `controleur` permet d'annuler la requête en cours.
const etat = {
  jeton: 0,
  controleur: null,
  idOuvert: null, // identifiant du moteur dont le détail est affiché, ou null si la liste est affichée
  idDemande: null, // identifiant demandé par l'onglet Diagnostic avant que le panneau soit prêt
  dernierId: null, // dernier moteur ouvert (pour rendre le focus à sa ligne au retour à la liste)
  masquees: {}, // courbes masquées par la légende du graphique du détail
  redessiner: null, // fonction qui redessine le graphique affiché (appelée quand la fenêtre change de taille), ou null
  pret: false,
};

// Les éléments de la page, trouvés une fois (voir `construirePanneau`).
const el = {};

// ============================================================================================================
// 2. Petits constructeurs
// ============================================================================================================

/**
 * Construit la structure fixe du panneau : titre, boutons, compteurs, notice de la base, erreur, corps, statuts.
 * @returns {void}
 */
function construirePanneau() {
  const panneau = document.getElementById("panneau-historique");
  vider(panneau);

  const entete = creer("div", "panneau-entete");
  ajouter(entete, [
    creer("h2", "titre-panneau", "Historique"),
    creer("p", "intro", "Ce que la base SQLite du serveur a enregistré : les moteurs suivis dans le Diagnostic ou le banc d'essai, avec leurs prédictions et leurs alertes."),
  ]);

  const actions = creer("div", "barre-actions");
  el.actualiser = creer("button", "bouton bouton-secondaire", "Actualiser");
  el.actualiser.type = "button";
  el.retour = creer("button", "bouton", "Retour à la liste des moteurs");
  el.retour.type = "button";
  el.retour.hidden = true;
  el.chargement = creer("span", "chargement");
  el.chargement.setAttribute("role", "status");
  ajouter(actions, [el.actualiser, el.retour, el.chargement]);

  el.compteurs = creer("div", "hist-compteurs");
  el.compteurs.hidden = true;
  el.notice = creer("div", "hist-notice");
  el.erreur = creer("div", "notice notice-erreur");
  el.erreur.setAttribute("role", "alert");
  el.corps = creer("div", "hist-corps");
  el.statuts = creer("section", "statuts");
  el.statuts.setAttribute("aria-label", "Statut des éléments montrés");
  el.statuts.id = "statuts-historique";

  ajouter(panneau, [entete, actions, el.compteurs, el.notice, el.erreur, el.corps, el.statuts]);

  el.actualiser.addEventListener("click", function () {
    if (etat.idOuvert !== null) {
      ouvrirDetail(etat.idOuvert, false); // « Actualiser » garde le focus sur son bouton
    } else {
      chargerListe();
    }
  });
  el.retour.addEventListener("click", function () {
    chargerListe();
  });
}

/**
 * Affiche les trois compteurs (moteurs, prédictions, alertes) lus dans le bloc « base » de l'API.
 * @param {Object} base Le bloc « base » : {active, nb_moteurs, nb_predictions, nb_alertes, remarque}.
 * @returns {void}
 */
function afficherCompteurs(base) {
  vider(el.compteurs);
  if (base.active === false) {
    // base illisible : des zéros affirmeraient une base vide, alors qu'on ne sait pas ce qu'elle contient
    el.compteurs.hidden = true;
    return;
  }
  const valeurs = [
    { nombre: base.nb_moteurs, nom: "moteurs enregistrés" },
    { nombre: base.nb_predictions, nom: "prédictions enregistrées" },
    { nombre: base.nb_alertes, nom: "alertes enregistrées" },
  ];
  for (let i = 0; i < valeurs.length; i++) {
    const fiche = creer("div", "fiche hist-compteur");
    ajouter(fiche, [
      creer("p", "hist-compteur-valeur", fr(valeurs[i].nombre, 0)),
      creer("p", "hist-compteur-nom", valeurs[i].nom),
    ]);
    el.compteurs.appendChild(fiche);
  }
  el.compteurs.hidden = false;
}

/**
 * Affiche la remarque de la base, telle que l'API la donne (jamais récrite ici).
 * @param {Object} base Le bloc « base ».
 * @returns {void}
 */
function afficherNoticeBase(base) {
  vider(el.notice);
  if (!base.remarque) {
    return;
  }
  let classe = "notice notice-info";
  if (base.active === false) {
    classe = "notice notice-avertissement";
  }
  const notice = creer("div", classe);
  notice.appendChild(creer("p", "", base.remarque));
  el.notice.appendChild(notice);
}

/**
 * Montre ou efface le message d'erreur du panneau.
 * @param {string} texte Le message, ou "" pour l'effacer.
 * @returns {void}
 */
function afficherErreur(texte) {
  el.erreur.textContent = texte;
}

/**
 * Prépare un nouveau chargement : annule le précédent, remet le message d'erreur à zéro et renvoie le jeton du nouveau.
 * @returns {Object} {jeton, signal} : le numéro de ce chargement et le signal d'annulation de sa requête.
 */
function nouveauChargement() {
  if (etat.controleur) {
    etat.controleur.abort();
  }
  etat.controleur = new AbortController();
  etat.jeton = etat.jeton + 1;
  afficherErreur("");
  return { jeton: etat.jeton, signal: etat.controleur.signal };
}

/**
 * Pose la ligne d'attente à côté des boutons et grise « Actualiser » pendant un chargement.
 * @param {string} texte Le texte d'attente, ou "" pour l'effacer.
 * @returns {void}
 */
function afficherAttente(texte) {
  el.chargement.textContent = texte;
  if (texte) {
    el.actualiser.setAttribute("aria-disabled", "true");
  } else {
    el.actualiser.removeAttribute("aria-disabled");
  }
}

// ============================================================================================================
// 3. La liste des moteurs
// ============================================================================================================

/**
 * Construit une cellule de tableau avec un texte.
 * @param {string} texte Le texte de la cellule.
 * @param {string} [classe] Une classe CSS ("cellule-texte" pour aligner à gauche).
 * @returns {HTMLElement} La cellule <td>.
 */
function cellule(texte, classe) {
  return creer("td", classe || "", texte);
}

/**
 * Construit le tableau des moteurs enregistrés. La première cellule de chaque ligne est un bouton : il s'utilise au clavier
 * et ouvre le détail du moteur. Un clic ailleurs sur la ligne fait la même chose, à la souris.
 * @param {Array<Object>} moteurs Les éléments « moteurs » de GET /historique.
 * @returns {HTMLElement} Le conteneur <div class="defile"> du tableau.
 */
function construireTableauMoteurs(moteurs) {
  const conteneur = creerDefile("Tableau des moteurs enregistrés", "hist-defile");
  const tableau = creer("table", "tableau tableau-moteurs tableau-empile");
  tableau.appendChild(creer("caption", "", "Moteurs enregistrés dans la base, les plus récents d'abord"));
  const tete = creer("thead");
  const ligneTete = creer("tr");
  const entetes = ["Moteur", "Sous-jeu", "Origine", "Référence", "Cycles enregistrés", "Prédictions", "Alertes", "Dernière activité"];
  for (let i = 0; i < entetes.length; i++) {
    const th = creer("th", "", entetes[i]);
    th.setAttribute("scope", "col");
    if (i >= 1 && i <= 3) {
      th.className = "cellule-texte";
    }
    ligneTete.appendChild(th);
  }
  tete.appendChild(ligneTete);
  tableau.appendChild(tete);

  const corps = creer("tbody");
  for (let i = 0; i < moteurs.length; i++) {
    const moteur = moteurs[i];
    const ligne = creer("tr", "hist-ligne-moteur");
    ligne.setAttribute("data-moteur", String(moteur.id_moteur));

    const celluleBouton = creer("th", "");
    celluleBouton.setAttribute("scope", "row");
    const bouton = creer("button", "bouton bouton-discret hist-bouton-moteur", "n° " + moteur.id_moteur);
    bouton.type = "button";
    bouton.setAttribute("aria-label", "Ouvrir le détail du moteur n° " + moteur.id_moteur + ", référence " + moteur.reference);
    celluleBouton.appendChild(bouton);

    ajouter(ligne, [
      celluleBouton,
      cellule(moteur.sous_jeu, "cellule-texte"),
      cellule(libelleOrigine(moteur.origine), "cellule-texte"),
      cellule(moteur.reference, "cellule-texte hist-reference"),
      cellule(fr(moteur.nb_lectures, 0)),
      cellule(fr(moteur.nb_predictions, 0)),
      cellule(fr(moteur.nb_alertes, 0)),
      cellule(formaterDate(moteur.derniere_activite), "cellule-texte"),
    ]);

    const identifiant = moteur.id_moteur;
    bouton.addEventListener("click", function (evenement) {
      evenement.stopPropagation();
      ouvrirDetail(identifiant, true);
    });
    ligne.addEventListener("click", function () {
      ouvrirDetail(identifiant, true);
    });
    corps.appendChild(ligne);
  }
  tableau.appendChild(corps);
  etiqueterCellules(tableau);
  conteneur.appendChild(tableau);
  return conteneur;
}

/**
 * Affiche la liste des moteurs, ou l'état vide qui invite à lancer un diagnostic.
 * @param {Object} reponse La réponse de GET /historique.
 * @returns {void}
 */
function afficherListe(reponse) {
  etat.idOuvert = null;
  etat.redessiner = null;
  el.retour.hidden = true;
  vider(el.corps);

  if (reponse.base && reponse.base.active === false) {
    // base illisible : on ne dit pas « aucun moteur » (des moteurs peuvent y être) et on n'invite pas à enregistrer
    const panne = creer("div", "etat-vide");
    ajouter(panne, [
      creer("h3", "", "La base du serveur est inaccessible"),
      creer("p", "intro", "L'historique ne peut pas être lu et les suivis ne sont pas enregistrés pour l'instant. Réessayez plus tard ou prévenez l'exploitant du serveur."),
    ]);
    el.corps.appendChild(panne);
    return;
  }

  if (reponse.moteurs.length === 0) {
    const vide = creer("div", "etat-vide");
    ajouter(vide, [
      creer("h3", "", "Aucun moteur enregistré pour l'instant"),
      creer("p", "intro", "La base se remplit quand vous suivez un moteur avec la case « Enregistrer ce suivi dans la base » cochée. Lancez un diagnostic ou le banc d'essai, puis revenez ici."),
    ]);
    const actions = creer("div", "barre-actions");
    const boutonDiagnostic = creer("button", "bouton bouton-principal", "Lancer un diagnostic");
    boutonDiagnostic.type = "button";
    boutonDiagnostic.addEventListener("click", function () {
      document.dispatchEvent(new CustomEvent("aero:ouvrir-onglet", { detail: { onglet: "suivi" } }));
    });
    const boutonBanc = creer("button", "bouton", "Lancer le banc d'essai");
    boutonBanc.type = "button";
    boutonBanc.addEventListener("click", function () {
      document.dispatchEvent(new CustomEvent("aero:ouvrir-onglet", { detail: { onglet: "banc" } }));
    });
    ajouter(actions, [boutonDiagnostic, boutonBanc]);
    vide.appendChild(actions);
    el.corps.appendChild(vide);
    return;
  }

  const fiche = creer("div", "fiche fiche-neutre");
  fiche.appendChild(creer("h3", "fiche-titre", "Moteurs enregistrés"));
  let phrase = "Cliquez sur un moteur pour voir ses prédictions par cycle, ses alertes et la version des modèles.";
  if (reponse.nb_total > reponse.moteurs.length) {
    phrase = phrase + " La liste montre les " + reponse.moteurs.length + " moteurs les plus récents sur " + fr(reponse.nb_total, 0) + ".";
  }
  fiche.appendChild(creer("p", "note", phrase));
  fiche.appendChild(construireTableauMoteurs(reponse.moteurs));
  el.corps.appendChild(fiche);

  // retour depuis un détail : le focus revient sur le bouton du moteur qu'on vient de quitter
  if (etat.dernierId !== null) {
    const bouton = el.corps.querySelector('tr[data-moteur="' + etat.dernierId + '"] button');
    if (bouton) {
      bouton.focus();
    }
    etat.dernierId = null; // le focus n'est rendu qu'une fois : les actualisations suivantes ne le déplacent pas
  }
}

/**
 * Charge la liste des moteurs depuis l'API et l'affiche (avec les compteurs, la remarque de la base et les statuts).
 * @returns {Promise<void>}
 */
async function chargerListe() {
  const chargement = nouveauChargement();
  afficherAttente("Lecture de la base en cours.");
  try {
    const reponse = await listerHistorique(LIMITE_LISTE, chargement.signal);
    if (chargement.jeton !== etat.jeton) {
      return; // une demande plus récente a pris le relais
    }
    afficherCompteurs(reponse.base);
    afficherNoticeBase(reponse.base);
    afficherListe(reponse);
    afficherStatuts(el.statuts, reponse.statuts);
  } catch (erreur) {
    if (estAnnulation(erreur) || chargement.jeton !== etat.jeton) {
      return;
    }
    let statut = 0;
    if (erreur instanceof ErreurApi) {
      statut = erreur.statut;
    }
    afficherErreur(messageErreurHistorique(statut, erreur.message, "liste"));
  } finally {
    if (chargement.jeton === etat.jeton) {
      afficherAttente("");
    }
  }
}

// ============================================================================================================
// 4. Le détail d'un moteur
// ============================================================================================================

/**
 * Construit une ligne « nom : valeur » de la liste de définitions de l'en-tête du moteur.
 * @param {string} nom Le nom de la donnée.
 * @param {string} valeur Sa valeur, déjà écrite.
 * @returns {HTMLElement} Un <div> qui contient <dt> et <dd>.
 */
function ligneDefinition(nom, valeur) {
  const ligne = creer("div", "hist-definition");
  ajouter(ligne, [creer("dt", "", nom), creer("dd", "", valeur)]);
  return ligne;
}

/**
 * Construit la fiche d'en-tête d'un moteur : numéro, référence, sous-jeu, origine, comptes et date d'enregistrement.
 * @param {Object} cumul Ce qui a été lu pour ce moteur (voir `ajouterPage`).
 * @returns {HTMLElement} La fiche.
 */
function construireEnteteMoteur(cumul) {
  const moteur = cumul.moteur;
  let classe = "fiche fiche-neutre";
  if (cumul.alertes.length > 0) {
    classe = "fiche fiche-alerte";
  }
  const fiche = creer("div", classe);
  const titre = creer("h3", "fiche-titre", "Moteur n° " + moteur.id_moteur);
  titre.setAttribute("tabindex", "-1");
  titre.id = "hist-titre-moteur";
  el.titreMoteur = titre;
  fiche.appendChild(titre);
  fiche.appendChild(creer("p", "hist-reference-longue", moteur.reference));

  const liste = creer("dl", "hist-definitions");
  // le premier vol est-il connu ? (une variable et un if, pas d'opérateur condensé : règle du dépôt)
  let premierVolConnu = "non";
  if (moteur.premier_vol_connu) {
    premierVolConnu = "oui";
  }
  const lignes = [
    ligneDefinition("Sous-jeu", moteur.sous_jeu),
    ligneDefinition("Origine", libelleOrigine(moteur.origine)),
    ligneDefinition("Enregistré le", formaterDate(moteur.cree_le)),
    ligneDefinition("Cycles enregistrés", fr(cumul.nb_lectures, 0)),
    ligneDefinition("Prédictions", fr(cumul.nb_predictions_total, 0)),
    ligneDefinition("Cycles avec prédiction", fr(cumul.nb_cycles_total, 0)),
    ligneDefinition("Alertes", fr(cumul.alertes.length, 0)),
    ligneDefinition("Premier vol connu", premierVolConnu),
  ];
  if (moteur.rul_vraie_finale !== null && moteur.rul_vraie_finale !== undefined) {
    lignes.push(ligneDefinition("Vraie RUL au dernier cycle enregistré", fr(moteur.rul_vraie_finale, 0) + " cycles"));
  }
  ajouter(liste, lignes);
  fiche.appendChild(liste);
  return fiche;
}

/**
 * Prépare ce qu'il faut pour dessiner : les séries avec leur style, la bande et les bornes.
 * @param {Object} cumul Ce qui a été lu pour ce moteur.
 * @returns {Object} {series (avec style), bande|null, seuils (liste, vide sans alerte), bornes}.
 */
function preparerGraphique(cumul) {
  const brutes = regrouperParModele(cumul.predictions);
  const series = [];
  let rangAutre = 0;
  for (let i = 0; i < brutes.length; i++) {
    let style = STYLE_RETENU;
    if (brutes[i].cle.indexOf(CLE_MODELE_RETENU) !== 0) {
      style = STYLES_AUTRES[rangAutre % STYLES_AUTRES.length];
      rangAutre = rangAutre + 1;
    }
    series.push({ id: brutes[i].cle, nom: brutes[i].nom, couleur: style.couleur, tirets: style.tirets, epaisseur: style.epaisseur, points: brutes[i].points, etiquetteFin: "" });
  }
  let bande = null;
  const serieBande = serieAvecBande(brutes);
  if (serieBande !== null) {
    bande = { id: "bande", nom: "Intervalle de " + serieBande.nom, couleur: "var(--accent)", points: pointsDeBande(serieBande) };
  }
  const seuils = seuilsEnregistres(cumul.alertes);
  let seuilPourBornes = 0;
  if (seuils.length > 0) {
    seuilPourBornes = seuils[seuils.length - 1]; // le plus grand : l'échelle doit le contenir
  }
  return { series: series, bande: bande, seuils: seuils, bornes: bornesGraphique(brutes, seuilPourBornes) };
}

/**
 * Construit le tableau des données du graphique : une ligne par cycle, une colonne par modèle.
 * @param {Array<Object>} series Les séries du graphique.
 * @returns {HTMLElement} Le tableau (dans son conteneur qui défile).
 */
function construireTableauCourbes(series) {
  const entetes = ["Cycle"];
  const parSerie = [];
  const cyclesVus = {};
  const cycles = [];
  for (let s = 0; s < series.length; s++) {
    entetes.push(series[s].nom + " (RUL prédite)");
    const valeurs = {};
    for (let i = 0; i < series[s].points.length; i++) {
      const point = series[s].points[i];
      valeurs[point.x] = point.y;
      if (!cyclesVus[point.x]) {
        cyclesVus[point.x] = true;
        cycles.push(point.x);
      }
    }
    parSerie.push(valeurs);
  }
  cycles.sort(function (a, b) {
    return a - b;
  });
  const lignes = [];
  for (let i = 0; i < cycles.length; i++) {
    const ligne = [String(cycles[i])];
    for (let s = 0; s < series.length; s++) {
      if (parSerie[s][cycles[i]] !== undefined) {
        ligne.push(fr(parSerie[s][cycles[i]], 1));
      } else {
        ligne.push("—");
      }
    }
    lignes.push(ligne);
  }
  return creerTableau("RUL prédite à chaque cycle, par modèle", entetes, lignes);
}

/**
 * Écrit une liste de seuils à la française : « 30 et 60 cycles », « 30, 45 et 60 cycles ».
 * @param {Array<number>} seuils Les seuils distincts, du plus petit au plus grand.
 * @returns {string} La liste écrite, suivie de « cycles ».
 */
function phraseSeuilsMultiples(seuils) {
  const textes = [];
  for (let i = 0; i < seuils.length; i++) {
    textes.push(fr(seuils[i], 0));
  }
  const dernier = textes.pop();
  return textes.join(", ") + " et " + dernier + " cycles";
}

/**
 * Construit la fiche du graphique « RUL prédite selon le cycle » : légende à bascule, dessin SVG et tableau équivalent.
 * Le dessin est refait à chaque bascule de la légende et quand la fenêtre change de largeur.
 * @param {Object} cumul Ce qui a été lu pour ce moteur.
 * @returns {HTMLElement} La fiche.
 */
function construireFicheCourbes(cumul) {
  const fiche = creer("div", "fiche");
  fiche.appendChild(creer("h3", "fiche-titre", "RUL prédite à chaque cycle"));
  if (cumul.predictions.length === 0) {
    fiche.appendChild(creer("p", "vide", "Ce moteur n'a aucune prédiction enregistrée : ses mesures sont en base, mais aucun modèle n'a encore prédit sa RUL."));
    return fiche;
  }
  fiche.appendChild(creer("p", "note", "La RUL est le nombre de cycles de vol qu'il reste au moteur (1 cycle = 1 vol). Chaque courbe est un modèle."));

  const prepare = preparerGraphique(cumul);
  if (prepare.seuils.length > 1) {
    fiche.appendChild(creer("p", "note", "Seuils d'alerte enregistrés : " + phraseSeuilsMultiples(prepare.seuils) + ". Le seuil a changé pendant le suivi, donc aucune ligne unique n'est tracée ; le tableau des alertes donne le seuil de chacune."));
  }
  const figure = creer("figure", "figure-graphique");
  const legende = creer("div", "legende-courbes");
  const conteneurSvg = creer("div", "conteneur-svg");
  ajouter(figure, [legende, conteneurSvg]);
  fiche.appendChild(figure);
  fiche.appendChild(creerDetails("Voir les données du graphique", construireTableauCourbes(prepare.series)));

  // l'état de la légende est celui du moteur affiché : on repart de zéro pour chaque moteur
  etat.masquees = {};

  /** Redessine le SVG à la largeur actuelle du conteneur. */
  function dessiner() {
    let largeur = conteneurSvg.clientWidth;
    if (!largeur) {
      largeur = 560;
    }
    let hauteur = 300;
    if (largeur < 520) {
      hauteur = 250;
    }
    const lignes = [];
    let phraseSeuil = "";
    if (prepare.seuils.length === 1) {
      lignes.push({ nom: "Seuil d'alerte " + fr(prepare.seuils[0], 0), y: prepare.seuils[0], couleur: "var(--alerte)" });
      phraseSeuil = " Le seuil d'alerte enregistré est de " + fr(prepare.seuils[0], 0) + " cycles.";
    } else if (prepare.seuils.length > 1) {
      // plusieurs seuils : une seule ligne affirmerait un seuil faux pour une partie des alertes, donc aucune ligne
      phraseSeuil = " Plusieurs seuils d'alerte ont été enregistrés : " + phraseSeuilsMultiples(prepare.seuils) + ". Aucune ligne de seuil n'est tracée.";
    }
    const svg = dessinerCourbes({
      titre: "RUL prédite selon le cycle",
      description: "Courbes de la RUL prédite par chaque modèle, du cycle " + prepare.bornes.xmin + " au cycle " + prepare.bornes.xmax + "." + phraseSeuil + " Les mêmes valeurs sont dans le tableau sous le graphique.",
      largeur: largeur,
      hauteur: hauteur,
      series: prepare.series,
      bande: prepare.bande,
      lignes: lignes,
      masquees: etat.masquees,
      xmin: prepare.bornes.xmin,
      xmax: prepare.bornes.xmax,
      ymax: prepare.bornes.ymax,
      titreX: "Cycle",
      titreY: "RUL (cycles)",
    });
    vider(conteneurSvg);
    conteneurSvg.appendChild(svg);
  }

  /** Refait la légende (l'état enfoncé de ses boutons) puis le dessin. */
  function dessinerTout() {
    const entrees = [];
    for (let i = 0; i < prepare.series.length; i++) {
      const serie = prepare.series[i];
      entrees.push({ id: serie.id, nom: serie.nom, couleur: serie.couleur, tirets: serie.tirets, epaisseur: serie.epaisseur, bande: false });
    }
    if (prepare.bande) {
      entrees.push({ id: prepare.bande.id, nom: prepare.bande.nom, couleur: prepare.bande.couleur, bande: true });
    }
    vider(legende);
    legende.appendChild(creerLegendeBascule(entrees, etat.masquees, function (identifiant) {
      if (etat.masquees[identifiant]) {
        delete etat.masquees[identifiant];
      } else {
        etat.masquees[identifiant] = true;
      }
      dessinerTout();
    }));
    dessiner();
  }

  // le conteneur n'a de largeur qu'une fois posé dans la page : on dessine après l'insertion (voir `afficherDetail`)
  etat.redessiner = dessiner;
  etat.dessinerTout = dessinerTout;
  return fiche;
}

/**
 * Construit la fiche des alertes enregistrées (cycle, modèle, RUL prédite, seuil, transmission).
 * @param {Object} cumul Ce qui a été lu pour ce moteur.
 * @returns {HTMLElement} La fiche.
 */
function construireFicheAlertes(cumul) {
  const fiche = creer("div", "fiche");
  fiche.appendChild(creer("h3", "fiche-titre", "Alertes enregistrées"));
  if (cumul.alertes.length === 0) {
    fiche.appendChild(creer("p", "vide", "Aucune alerte n'a été enregistrée pour ce moteur : aucune prédiction n'est passée sous le seuil d'alerte."));
    return fiche;
  }
  // retrouve la prédiction de chaque alerte (RUL prédite et nom du modèle) par son identifiant
  const parIdentifiant = {};
  for (let i = 0; i < cumul.predictions.length; i++) {
    parIdentifiant[cumul.predictions[i].id_prediction] = cumul.predictions[i];
  }
  const lignes = [];
  for (let i = 0; i < cumul.alertes.length; i++) {
    const alerte = cumul.alertes[i];
    const prediction = parIdentifiant[alerte.id_prediction];
    let nomModele = alerte.modele;
    let rul = "—";
    if (prediction) {
      nomModele = prediction.modele.nom;
      rul = fr(prediction.rul_predite, 1);
    }
    lignes.push([String(alerte.cycle), nomModele, rul, fr(alerte.seuil, 0), String(alerte.statut_gmao)]);
  }
  fiche.appendChild(creerTableau("Alertes émises pour ce moteur", ["Cycle", "Modèle", "RUL prédite (cycles)", "Seuil (cycles)", "Transmission à la GMAO"], lignes));
  return fiche;
}

/**
 * Construit la fiche « Version des modèles » : mode, sous-jeu, commit et empreinte du fichier de chaque modèle qui a prédit.
 * @param {Object} cumul Ce qui a été lu pour ce moteur.
 * @returns {HTMLElement|null} La fiche, ou null s'il n'y a aucune prédiction.
 */
function construireFicheModeles(cumul) {
  const modeles = resumerModeles(cumul.predictions);
  if (modeles.length === 0) {
    return null;
  }
  const fiche = creer("div", "fiche");
  fiche.appendChild(creer("h3", "fiche-titre", "Version des modèles"));
  fiche.appendChild(creer("p", "note", "Chaque prédiction garde la version exacte du modèle qui l'a calculée."));
  const lignes = [];
  for (let i = 0; i < modeles.length; i++) {
    const modele = modeles[i];
    lignes.push([modele.nom, libelleMode(modele.mode), modele.sous_jeu, String(modele.commit), String(modele.empreinte_fichier), fr(modele.nb_predictions, 0)]);
  }
  fiche.appendChild(creerTableau("Modèles qui ont prédit pour ce moteur", ["Modèle", "Mode", "Sous-jeu", "Commit", "Empreinte du fichier", "Prédictions"], lignes));
  return fiche;
}

/**
 * Affiche le détail d'un moteur à partir de ce qui a été lu.
 * @param {Object} cumul Ce qui a été lu (voir `ajouterPage`).
 * @param {boolean} tronque Vrai si la lecture s'est arrêtée à la limite de sécurité avant la dernière page.
 * @param {boolean} donnerFocus Vrai si la personne vient de demander ce détail (clic sur un moteur, « Voir dans l'historique ») : le
 *   focus va au titre. Faux pour une relecture automatique (retour sur l'onglet, « Actualiser ») : le focus reste où il est, sinon la
 *   navigation aux flèches entre les onglets serait coupée.
 * @returns {void}
 */
function afficherDetail(cumul, tronque, donnerFocus) {
  etat.idOuvert = cumul.moteur.id_moteur;
  etat.dernierId = cumul.moteur.id_moteur;
  el.retour.hidden = false;
  vider(el.corps);

  if (tronque) {
    const notice = creer("div", "notice notice-avertissement");
    notice.appendChild(creer("p", "", "Ce moteur a plus de cycles que la page n'en lit (" + nombreEtNom(cumul.pages, "page", "pages") + " de " + CYCLES_PAR_PAGE + " cycles). La suite n'est pas affichée."));
    el.corps.appendChild(notice);
  }
  el.corps.appendChild(construireEnteteMoteur(cumul));
  const ficheCourbes = construireFicheCourbes(cumul);
  const ficheAlertes = construireFicheAlertes(cumul);
  const ficheModeles = construireFicheModeles(cumul);
  ajouter(el.corps, [ficheCourbes, ficheAlertes, ficheModeles]);

  // le graphique est dessiné maintenant que son conteneur est dans la page (il a une largeur)
  if (cumul.predictions.length > 0 && etat.dessinerTout) {
    etat.dessinerTout();
  }
  if (donnerFocus) {
    el.titreMoteur.focus();
  }
}

/**
 * Lit toutes les pages de l'historique d'un moteur (en suivant « cycle_suivant ») puis affiche son détail.
 * @param {number} idMoteur L'identifiant du moteur en base.
 * @param {boolean} donnerFocus Vrai si la personne a demandé ce détail (voir `afficherDetail`).
 * @returns {Promise<void>}
 */
async function ouvrirDetail(idMoteur, donnerFocus) {
  const chargement = nouveauChargement();
  afficherAttente("Lecture du moteur n° " + idMoteur + " en cours.");
  etat.redessiner = null;
  etat.dessinerTout = null;
  try {
    let cumul = null;
    let page = await lireHistorique(idMoteur, CYCLES_PAR_PAGE, 1, chargement.signal);
    cumul = ajouterPage(cumul, page);
    // suivre la pagination jusqu'au bout, avec une limite de sécurité (voir pur_historique.js)
    while (pageSuivanteAttendue(page, cumul.pages)) {
      if (chargement.jeton !== etat.jeton) {
        return;
      }
      page = await lireHistorique(idMoteur, CYCLES_PAR_PAGE, page.cycle_suivant, chargement.signal);
      cumul = ajouterPage(cumul, page);
    }
    if (chargement.jeton !== etat.jeton) {
      return;
    }
    const tronque = page.cycle_suivant !== null && page.cycle_suivant !== undefined;
    afficherDetail(cumul, tronque, donnerFocus);
    afficherStatuts(el.statuts, cumul.statuts);
  } catch (erreur) {
    if (estAnnulation(erreur) || chargement.jeton !== etat.jeton) {
      return;
    }
    let statut = 0;
    if (erreur instanceof ErreurApi) {
      statut = erreur.statut;
    }
    // l'erreur s'affiche au-dessus d'un corps vidé : le bouton « Retour à la liste » reste la sortie
    vider(el.corps);
    el.retour.hidden = false;
    afficherErreur(messageErreurHistorique(statut, erreur.message, "moteur"));
  } finally {
    if (chargement.jeton === etat.jeton) {
      afficherAttente("");
    }
  }
}

/**
 * Lit seulement les compteurs et la remarque de la base (appel d'une ligne), pour les montrer au-dessus d'un détail ouvert
 * directement depuis le Diagnostic. Une erreur est ignorée : le détail dit déjà ce qui ne va pas.
 * @returns {Promise<void>}
 */
async function chargerCompteurs() {
  try {
    const reponse = await listerHistorique(1);
    afficherCompteurs(reponse.base);
    afficherNoticeBase(reponse.base);
  } catch (erreur) {
    // volontairement ignorée : voir le commentaire de la fonction
  }
}

// ============================================================================================================
// 5. Fonctions exportées (appelées par principal.js)
// ============================================================================================================

/**
 * Démarre l'onglet « Historique » (appelée une fois par principal.js) : construit le panneau et branche le redimensionnement.
 * @returns {void}
 */
export function demarrerHistorique() {
  construirePanneau();
  etat.pret = true;
  // le graphique du détail est redessiné quand la fenêtre change de largeur
  window.addEventListener("resize", function () {
    const panneau = document.getElementById("panneau-historique");
    if (etat.redessiner && !panneau.hidden) {
      etat.redessiner();
    }
  });
}

/**
 * Appelée à chaque ouverture de l'onglet « Historique » : lit la liste, ou le moteur demandé par le Diagnostic.
 * @returns {void}
 */
export function ouvrirHistorique() {
  if (!etat.pret) {
    return;
  }
  if (etat.idDemande !== null) {
    const identifiant = etat.idDemande;
    etat.idDemande = null;
    chargerCompteurs();
    ouvrirDetail(identifiant, true);
    return;
  }
  if (etat.idOuvert !== null) {
    ouvrirDetail(etat.idOuvert, false); // on revient sur l'onglet : le détail est relu, la base a pu changer ; le focus ne bouge pas
    return;
  }
  chargerListe();
}

/**
 * Ouvre l'historique d'un moteur précis (appelée par principal.js quand l'onglet Diagnostic envoie l'événement
 * « aero:ouvrir-historique »). L'onglet est déjà ouvert quand elle est appelée.
 * @param {number} idMoteur L'identifiant du moteur en base.
 * @returns {void}
 */
export function ouvrirHistoriqueSur(idMoteur) {
  if (!etat.pret) {
    etat.idDemande = idMoteur;
    return;
  }
  etat.idDemande = null;
  chargerCompteurs();
  ouvrirDetail(idMoteur, true);
}
