// pur.js : les fonctions « pures » de la page, c'est-à-dire sans aucun accès à la page web (pas de document, pas de
// fetch). Elles prennent des données et renvoient des données : on peut donc les tester seules avec Node
// (tests/test_interface_js.py). Ce module n'importe rien, pour que ce test puisse le charger tel quel.

// ---- Les quatre statuts d'alerte ----
// Libellés COPIÉS MOT POUR MOT de src/donnees_demo.py (LIBELLES_STATUTS), eux-mêmes fondés sur src/alertes.py.
export const ALERTE_MANQUEE = "ALERTE MANQUÉE";
export const ALERTE_CORRECTE = "Alerte correcte";
export const FAUSSE_ALERTE = "Fausse alerte";
export const RIEN_A_SIGNALER = "Rien à signaler";

/**
 * Dit si une RUL prédite déclenche l'alerte. Règle de src/alertes.py (classer_alerte) : alerte si la RUL prédite est
 * inférieure OU ÉGALE au seuil. La page la recalcule elle-même, pour que changer le seuil n'oblige pas à refaire
 * les prédictions (la RUL prédite ne dépend pas du seuil).
 * @param {number} rulPredite La RUL prédite, en cycles.
 * @param {number} seuil Le seuil d'alerte, en cycles.
 * @returns {boolean} Vrai si alerte.
 */
export function enAlerte(rulPredite, seuil) {
  return rulPredite <= seuil;
}

/**
 * Classe une alerte comme src/alertes.py (classer_alerte) : « proche de la panne » veut dire vraie RUL <= seuil.
 * @param {boolean} alerte Vrai si une alerte a été émise.
 * @param {number} rulVraie La vraie RUL à ce cycle.
 * @param {number} seuil Le seuil d'alerte, en cycles.
 * @returns {string} L'un des quatre libellés ci-dessus.
 */
export function classerAlerte(alerte, rulVraie, seuil) {
  const procheDeLaPanne = rulVraie <= seuil;
  if (procheDeLaPanne && alerte) {
    return ALERTE_CORRECTE;
  }
  if (procheDeLaPanne && !alerte) {
    return ALERTE_MANQUEE;
  }
  if (!procheDeLaPanne && alerte) {
    return FAUSSE_ALERTE;
  }
  return RIEN_A_SIGNALER;
}

/**
 * Trie des lignes de mesures par numéro de cycle croissant (tri stable : à égalité, l'ordre d'origine est gardé).
 * Un fichier « à l'envers » est ainsi remis dans l'ordre : le rejeu n'envoie jamais un cycle futur avant un cycle passé.
 * @param {Array<string>} lignes Les lignes de données.
 * @param {Array<number>} numeros Le numéro de cycle de chaque ligne (même longueur).
 * @returns {Object} {lignes, numeros, etaitTrie} : les listes triées, et vrai si l'ordre d'origine était déjà croissant.
 */
export function trierParCycle(lignes, numeros) {
  const positions = [];
  for (let i = 0; i < lignes.length; i++) {
    positions.push(i);
  }
  positions.sort(function (a, b) {
    if (numeros[a] !== numeros[b]) {
      return numeros[a] - numeros[b];
    }
    return a - b;
  });
  const lignesTriees = [];
  const numerosTries = [];
  let etaitTrie = true;
  for (let i = 0; i < positions.length; i++) {
    lignesTriees.push(lignes[positions[i]]);
    numerosTries.push(numeros[positions[i]]);
    if (positions[i] !== i) {
      etaitTrie = false;
    }
  }
  return { lignes: lignesTriees, numeros: numerosTries, etaitTrie: etaitTrie };
}

/**
 * Découpe le texte d'un fichier de mesures : en-tête éventuel, lignes de données triées par cycle, numéro de cycle de
 * chaque ligne. La validation sérieuse est faite par l'API ; ici on prépare seulement le rejeu.
 * @param {string} texte Le contenu du fichier (C-MAPSS à espaces ou CSV avec en-tête).
 * @returns {Object} {entete, lignes, numeros, etaitTrie} ; « entete » vaut "" s'il n'y en a pas.
 */
export function decouperFichier(texte) {
  const brutes = texte.split(/\r?\n/);
  let entete = "";
  let separateur = /\s+/;
  let positionCycle = 1; // dans un fichier C-MAPSS, le cycle est la 2e colonne
  const lignes = [];
  const numeros = [];
  let premiere = true;
  for (let i = 0; i < brutes.length; i++) {
    const propre = brutes[i].trim();
    if (propre === "") {
      continue;
    }
    if (premiere && propre.toLowerCase().indexOf("unit_number") !== -1) {
      premiere = false;
      entete = propre;
      if (propre.indexOf(";") !== -1 && propre.indexOf(",") === -1) {
        separateur = ";";
      } else {
        separateur = ",";
      }
      const noms = propre.split(separateur);
      for (let j = 0; j < noms.length; j++) {
        if (noms[j].trim().replace(/"/g, "").toLowerCase() === "time_cycles") {
          positionCycle = j;
        }
      }
      continue;
    }
    premiere = false;
    const cases = propre.split(separateur);
    let numero = Number(String(cases[positionCycle]).replace(/"/g, ""));
    if (!Number.isInteger(numero)) {
      numero = lignes.length + 1; // numéro illisible : l'API dira ce qui ne va pas, on numérote par position
    }
    lignes.push(propre);
    numeros.push(numero);
  }
  const triees = trierParCycle(lignes, numeros);
  return { entete: entete, lignes: triees.lignes, numeros: triees.numeros, etaitTrie: triees.etaitTrie };
}

/**
 * Fabrique le corps de la requête POST /predire pour les n premières lignes du suivi.
 * C'est ICI qu'on garantit que seules les lignes 1..n quittent la page : `slice(0, n)` coupe tout ce qui suit.
 * @param {Object} p Les paramètres : {source ("test" ou "fichier"), lignes, entete, n, sousJeu, origineConnue, seuil}.
 * @returns {Object} Le corps JSON de la requête (« mesures » pour un moteur de test, « texte » pour un fichier).
 */
export function construireDemande(p) {
  const demande = {
    sous_jeu: p.sousJeu,
    origine_connue: p.origineConnue,
    seuil_alerte: p.seuil,
  };
  const prefixe = p.lignes.slice(0, p.n);
  if (p.source === "test") {
    demande.mesures = prefixe;
  } else {
    let texte = prefixe.join("\n");
    if (p.entete !== "") {
      texte = p.entete + "\n" + texte;
    }
    demande.texte = texte;
  }
  return demande;
}

// ============================================================================================================
// Cascade d'explication (graphique en cascade horizontale)
// ============================================================================================================

/**
 * Dit en mots l'effet d'une contribution sur la RUL prédite.
 * @param {number} valeur La contribution, en cycles (positive : elle ajoute des cycles).
 * @returns {string} « allonge », « raccourcit » ou « sans effet ».
 */
export function sensEcrit(valeur) {
  if (valeur > 0) {
    return "allonge";
  }
  if (valeur < 0) {
    return "raccourcit";
  }
  return "sans effet";
}

/**
 * Calcule les barres d'une cascade : départ à la référence, une barre flottante par capteur (qui commence là où la
 * précédente finit), une barre « autres variables », puis l'arrivée à la prédiction du modèle. Aucune mise en page ici :
 * seulement des positions en cycles (testables avec Node).
 * @param {Object} p {reference, contributions: [{capteur, libelle, contribution}], autres, prediction} (en cycles).
 * @returns {Object} {lignes, minimum, maximum, axeMin, axeMax, axeCoupe, cumulFinal, ecart}. Chaque ligne : {type ("reference", "contribution",
 *   "autres", "prediction"), capteur, libelle, valeur, debut, fin, sens}. « ecart » vaut cumulFinal - prediction : 0 si la
 *   référence plus toutes les contributions retombe exactement sur la prédiction. « axeMin » et « axeMax » bornent l'axe
 *   du graphique ; « axeCoupe » est vrai seulement si cet axe ne part PAS de zéro (les barres de départ et d'arrivée sont
 *   alors coupées à gauche et ne sont pas proportionnelles).
 */
export function calculerCascade(p) {
  const lignes = [];
  lignes.push({ type: "reference", capteur: "", libelle: "Référence", valeur: p.reference, debut: 0, fin: p.reference, sens: "" });
  let cumul = p.reference;
  for (let i = 0; i < p.contributions.length; i++) {
    const c = p.contributions[i];
    lignes.push({ type: "contribution", capteur: c.capteur, libelle: c.libelle, valeur: c.contribution, debut: cumul, fin: cumul + c.contribution, sens: sensEcrit(c.contribution) });
    cumul = cumul + c.contribution;
  }
  lignes.push({ type: "autres", capteur: "autres", libelle: "Autres variables (somme du reste)", valeur: p.autres, debut: cumul, fin: cumul + p.autres, sens: sensEcrit(p.autres) });
  cumul = cumul + p.autres;
  lignes.push({ type: "prediction", capteur: "", libelle: "Prédiction du modèle", valeur: p.prediction, debut: 0, fin: p.prediction, sens: "" });
  let minimum = 0;
  let maximum = 0;
  for (let i = 0; i < lignes.length; i++) {
    minimum = Math.min(minimum, lignes[i].debut, lignes[i].fin);
    maximum = Math.max(maximum, lignes[i].debut, lignes[i].fin);
  }
  // axe du graphique : il ne part PAS de zéro (sinon des contributions de quelques cycles seraient invisibles à côté d'une
  // référence de 125 cycles) ; il couvre seulement le chemin parcouru (référence, cumuls, prédiction), avec une marge
  let axeMin = Math.min(p.reference, p.prediction);
  let axeMax = Math.max(p.reference, p.prediction);
  for (let i = 1; i < lignes.length - 1; i++) {
    axeMin = Math.min(axeMin, lignes[i].debut, lignes[i].fin);
    axeMax = Math.max(axeMax, lignes[i].debut, lignes[i].fin);
  }
  const marge = Math.max((axeMax - axeMin) * 0.12, 1);
  return { lignes: lignes, minimum: minimum, maximum: maximum, axeMin: axeMin - marge, axeMax: axeMax + marge, axeCoupe: axeMin - marge > 0, cumulFinal: cumul, ecart: cumul - p.prediction };
}

/**
 * Convertit une valeur de données en position (pixels) sur un axe linéaire.
 * @param {number} valeur La valeur (en cycles).
 * @param {number} minimum La valeur au bord gauche de l'axe.
 * @param {number} maximum La valeur au bord droit de l'axe.
 * @param {number} pixelMin La position du bord gauche.
 * @param {number} pixelMax La position du bord droit.
 * @returns {number} La position en pixels.
 */
export function echelleLineaire(valeur, minimum, maximum, pixelMin, pixelMax) {
  if (maximum === minimum) {
    return pixelMin;
  }
  return pixelMin + ((valeur - minimum) / (maximum - minimum)) * (pixelMax - pixelMin);
}

/**
 * Calcule une empreinte simple d'un texte (somme pondérée des caractères, sur 32 bits). Elle sert à distinguer deux
 * fichiers qui ont le même nom et le même nombre de lignes mais pas le même contenu (clé de la mémoire des explications).
 * Ce n'est pas une empreinte de sécurité : deux textes différents peuvent, très rarement, avoir la même.
 * @param {string} texte Le contenu du fichier.
 * @returns {string} L'empreinte, en hexadécimal.
 */
export function empreinteTexte(texte) {
  let h = 0;
  for (let i = 0; i < texte.length; i++) {
    h = (Math.imul(h, 31) + texte.charCodeAt(i)) | 0;
  }
  return (h >>> 0).toString(16);
}

/**
 * Colle l'adresse de base de l'API devant un chemin (« /predire »). Base vide : même serveur que la page (cas local), le
 * chemin est rendu tel quel. Base avec ou sans barre finale : le résultat n'a jamais deux barres de suite à la jointure.
 * @param {string} base L'adresse de l'API (adresse de type https, avec ou sans barre finale), ou "" pour le même serveur.
 * @param {string} chemin Le chemin, qui commence par une barre (« /sante »).
 * @returns {string} L'adresse complète.
 */
export function adresseComplete(base, chemin) {
  let propre = String(base || "").trim();
  while (propre.length > 0 && propre.charAt(propre.length - 1) === "/") {
    propre = propre.slice(0, propre.length - 1);
  }
  return propre + chemin;
}

/**
 * Valide l'adresse de l'API lue dans config.json. Acceptées : "" (même serveur que la page) ou une adresse en https, sans
 * identifiants, sans chemin autre que « / », sans requête ni fragment, sans espace ni caractère de contrôle. Exception
 * volontaire pour les essais locaux : http est accepté SEULEMENT pour 127.0.0.1 et localhost (aucune clé ne circule alors
 * sur un réseau). Tout le reste est refusé : la page n'appelle alors AUCUNE adresse et n'envoie aucune clé.
 * @param {*} texte La valeur de « adresse_api ».
 * @returns {Object} {valide, base, raison} : « base » est l'adresse normalisée (sans barre finale) quand elle est valide.
 */
export function validerAdresseApi(texte) {
  if (typeof texte !== "string") {
    return { valide: false, base: "", raison: "adresse_api doit être un texte." };
  }
  if (texte === "") {
    return { valide: true, base: "", raison: "" };
  }
  // un espace, un retour à la ligne ou un caractère de contrôle n'a rien à faire dans une adresse (le navigateur les « corrigerait » en silence)
  if (/[\s\u0000-\u001f\u007f]/.test(texte)) {
    return { valide: false, base: "", raison: "l'adresse contient un espace ou un caractère de contrôle." };
  }
  if (texte.indexOf("?") !== -1 || texte.indexOf("#") !== -1) {
    return { valide: false, base: "", raison: "l'adresse ne doit contenir ni requête ni fragment." };
  }
  let url = null;
  try {
    url = new URL(texte);
  } catch (erreur) {
    return { valide: false, base: "", raison: "l'adresse n'est pas une adresse web valide." };
  }
  const local = url.hostname === "127.0.0.1" || url.hostname === "localhost";
  const protocoleSecurise = url.protocol === "https:";
  const protocoleLocal = url.protocol === "http:" && local;
  if (!protocoleSecurise && !protocoleLocal) {
    return { valide: false, base: "", raison: "l'adresse doit commencer par https (http n'est accepté que pour 127.0.0.1 et localhost)." };
  }
  if (url.username !== "" || url.password !== "") {
    return { valide: false, base: "", raison: "l'adresse ne doit pas contenir d'identifiants." };
  }
  if (url.pathname !== "/") {
    return { valide: false, base: "", raison: "l'adresse ne doit pas contenir de chemin." };
  }
  return { valide: true, base: url.origin, raison: "" };
}

/**
 * Choisit la clé à envoyer (en-tête X-API-Key) pour un appel, ou "" pour n'en envoyer aucune. Règles :
 * jamais de clé si l'adresse de l'API est invalide ; la clé de SUPERVISION part aux seules routes « /supervision/... » ;
 * la clé de CONSULTATION part aux seules routes de lecture et de prédiction, et seulement si le serveur ne dit pas que la
 * consultation est ouverte ; aucune clé ne part vers « /sante » (la sonde de santé est ouverte).
 * @param {Object} p {chemin, adresseValide, cleSupervision, cleConsultation, consultationActive}. « consultationActive » vaut
 *   true, false, ou null tant que /sante n'a pas répondu.
 * @returns {string} La clé à envoyer, ou "".
 */
export function choisirCleEnvoyee(p) {
  if (!p.adresseValide) {
    return "";
  }
  if (p.chemin.indexOf("/supervision/") === 0) {
    return p.cleSupervision;
  }
  if (p.chemin === "/sante" || p.chemin.indexOf("/sante?") === 0) {
    return "";
  }
  if (p.consultationActive === false) {
    return "";
  }
  return p.cleConsultation;
}

// ============================================================================================================
// Enregistrement en base, ruban de potentiel, regroupement des modèles
// ============================================================================================================

// Longueur maximale de la référence d'un suivi (src/base_donnees.py : LONGUEUR_REFERENCE_MAX).
export const LONGUEUR_REFERENCE_MAX = 80;

// Plafond de la RUL à l'entraînement (src/contrat_predictions.py : PLAFOND_RUL). Une seule copie pour les modules qui importent
// pur.js ; tests/test_interface_banc.py vérifie qu'elle vaut celle du serveur (pur_historique.js, autonome, garde la sienne).
export const RUL_PLAFOND = 125;

/**
 * Fabrique le champ « suivi » de POST /predire : l'origine du moteur et une référence qui l'identifie en base.
 * L'API identifie un moteur par (origine, sous-jeu, référence) et refuse (409) qu'un même cycle revienne avec d'autres
 * valeurs. La référence doit donc être DIFFÉRENTE dès que deux suivis n'envoient pas les mêmes valeurs au même numéro de
 * cycle : un autre moteur de test, un autre fichier (empreinte de son contenu), un autre sous-jeu, ou le mode « sans
 * origine » (dont le début de suivi décalé change les cycles envoyés et les prédictions de chaque cycle).
 * Le NOM du fichier déposé n'entre jamais dans la référence : GET /historique la montre à tout visiteur, et un nom de fichier
 * peut être confidentiel. L'empreinte du contenu suffit à distinguer deux fichiers.
 * @param {Object} p {source ("test" ou "fichier"), sousJeu, numero (moteur de test), empreinteFichier,
 *   origineConnue, debut (premier cycle du suivi en mode sans origine)}.
 * @returns {Object} {origine, reference} : la référence fait de 1 à 80 caractères, sans caractère que l'API refuse.
 */
export function construireSuivi(p) {
  let origine = "test_nasa";
  let reference = "";
  if (p.source === "fichier") {
    origine = "fichier";
    reference = p.sousJeu + "-f" + p.empreinteFichier;
  } else {
    reference = p.sousJeu + "-" + p.numero;
  }
  if (!p.origineConnue) {
    let debut = Number(p.debut);
    if (!Number.isInteger(debut) || debut < 1) {
      debut = 1;
    }
    reference = reference + "-so" + debut;
  }
  reference = nettoyerTexte(reference);
  // l'API compte en points de code (comme Array.from), pas en unités UTF-16 : on coupe de la même façon pour ne jamais
  // laisser la moitié d'un caractère
  const caracteres = Array.from(reference);
  if (caracteres.length > LONGUEUR_REFERENCE_MAX) {
    reference = caracteres.slice(0, LONGUEUR_REFERENCE_MAX).join("");
  }
  return { origine: origine, reference: reference };
}

/**
 * Enlève d'un texte tout ce que verifier_suivi (src/base_donnees.py) refuse : toute catégorie Unicode commençant par C
 * (contrôle, caractères invisibles de format comme U+00AD ou U+200D, moitiés d'emoji, usage privé, non attribué) et les
 * séparateurs de ligne et de paragraphe (U+2028, U+2029).
 * @param {string} texte Le texte à nettoyer.
 * @returns {string} Le texte sans ces caractères.
 */
export function nettoyerTexte(texte) {
  return texte.replace(/[\p{C}\u2028\u2029]/gu, "");
}

/**
 * Écrit un nombre suivi de son nom, au pluriel quand il le faut (« 1 alerte », « 2 alertes »).
 * @param {number} nombre Le nombre.
 * @param {string} singulier Le nom au singulier.
 * @param {string} pluriel Le nom au pluriel.
 * @returns {string} Par exemple « 2 alertes ».
 */
export function nombreEtNom(nombre, singulier, pluriel) {
  if (nombre === 1) {
    return nombre + " " + singulier;
  }
  return nombre + " " + pluriel;
}

/**
 * Dit pourquoi une réponse de POST /predire avec « suivi » n'est pas entièrement enregistrée (« enregistre » faux).
 * @param {Object} reponse La réponse de l'API (champs « enregistrement » et « id_moteur »).
 * @returns {string} Une phrase sans point final, par exemple « 2 prédictions de ce moteur sont déjà en base avec une autre valeur ».
 */
export function raisonNonEnregistre(reponse) {
  const bilan = reponse.enregistrement;
  if (!bilan) {
    return "la base du serveur n'a rien pu écrire (base pleine ou inutilisable)";
  }
  const morceaux = [];
  const differentes = bilan.predictions_deja_presentes_differentes.length;
  if (differentes > 0) {
    morceaux.push(nombreEtNom(differentes, "prédiction de ce moteur est déjà en base avec une autre valeur", "prédictions de ce moteur sont déjà en base avec une autre valeur") + " (la première est gardée)");
  }
  const contradictoires = bilan.alertes_contradictoires.length;
  if (contradictoires > 0) {
    morceaux.push(nombreEtNom(contradictoires, "alerte ne correspond pas à celle déjà en base", "alertes ne correspondent pas à celles déjà en base"));
  }
  if (morceaux.length === 0) {
    return "la base n'a pas confirmé l'enregistrement de tout ce cycle";
  }
  return morceaux.join(" ; ");
}

// Début des avertissements de l'API pour un modèle absent (api/principal.py : avertissements_indisponibles).
const DEBUT_MODELE_INDISPONIBLE = "Modèle indisponible, absent de cette réponse : ";

/**
 * Sépare les avertissements de l'API : les modèles indisponibles (une ligne « non déployé » chacun dans le tableau) et les autres.
 * @param {Array<string>} avertissements La liste « avertissements » de la réponse de /predire.
 * @returns {Object} {indisponibles: [{nom, raison, texte}], autres: [texte]}.
 */
export function analyserAvertissements(avertissements) {
  const indisponibles = [];
  const autres = [];
  for (let i = 0; i < avertissements.length; i++) {
    const texte = avertissements[i];
    if (texte.indexOf(DEBUT_MODELE_INDISPONIBLE) !== 0) {
      autres.push(texte);
      continue;
    }
    const reste = texte.slice(DEBUT_MODELE_INDISPONIBLE.length);
    const coupure = reste.indexOf(" (");
    let nom = reste;
    let raison = "";
    if (coupure !== -1) {
      nom = reste.slice(0, coupure);
      raison = reste.slice(coupure + 2);
      if (raison.slice(-2) === ").") {
        raison = raison.slice(0, -2);
      }
    }
    indisponibles.push({ nom: nom, raison: raison, texte: texte });
  }
  return { indisponibles: indisponibles, autres: autres };
}

// Clé du modèle retenu (l'ensemble de 5 LSTM). L'API ne le marque pas dans ses réponses : tous les onglets lisent cette
// constante unique (Diagnostic, Banc d'essai, Modèles, Historique).
export const CLE_MODELE_RETENU = "lstm";

// Sous-jeux où le choix du modèle retenu est acté. docs/04_evaluation.md : pour FD003 et FD004, « décision de l'équipe attendue »
// (sur FD003, XGBoost fait mieux au test que l'ensemble). Aucun texte ne doit présenter ces deux sous-jeux comme tranchés.
export const SOUS_JEUX_RETENU_ACTE = ["FD001", "FD002"];

// Réserve à écrire partout où l'on parle du « modèle retenu » sur l'ensemble des quatre sous-jeux.
export const RESERVE_RETENU = "Modèle retenu sur FD001 et FD002. Sur FD003 et FD004, la décision de l'équipe est attendue : l'ensemble de 5 LSTM y est mis en avant, pas encore retenu.";

/**
 * Dit si le choix du modèle retenu est acté pour un sous-jeu.
 * @param {string} sousJeu « FD001 » à « FD004 ».
 * @returns {boolean} Vrai si le sous-jeu est dans SOUS_JEUX_RETENU_ACTE.
 */
export function retenuActeSur(sousJeu) {
  return SOUS_JEUX_RETENU_ACTE.indexOf(sousJeu) !== -1;
}

// Clés des modèles de deep learning (src/inference.py : réseaux de neurones) ; tous les autres sont du machine learning.
export const CLES_DEEP_LEARNING = ["lstm", "cnn1d", "lstm_1_reseau"];

// Clés de la référence sans apprentissage : une simple moyenne, rangée à part (ce n'est ni du deep ni du machine learning).
export const CLES_REFERENCE = ["reference_naive"];

/**
 * Dit à quelle famille appartient un modèle, d'après sa clé.
 * @param {string} cle La clé du modèle (« lstm », « xgboost_phase3 », « reference_naive »...).
 * @returns {string} « deep » (réseaux de neurones), « reference » (la moyenne, sans apprentissage) ou « machine » (arbres).
 */
export function familleDuModele(cle) {
  if (CLES_DEEP_LEARNING.indexOf(cle) !== -1) {
    return "deep";
  }
  if (CLES_REFERENCE.indexOf(cle) !== -1) {
    return "reference";
  }
  return "machine";
}

/**
 * Dit à quelle famille appartient un modèle indisponible, d'après son nom affiché (la clé n'est pas dans l'avertissement).
 * @param {string} nom Le nom du modèle (« Ensemble de 5 LSTM », « CNN 1D », « Reference naive (moyenne) »...).
 * @returns {string} « deep », « reference » ou « machine ».
 */
export function familleDuNom(nom) {
  const bas = nom.toLowerCase();
  if (bas.indexOf("lstm") !== -1 || bas.indexOf("cnn") !== -1) {
    return "deep";
  }
  if (bas.indexOf("reference") !== -1 || bas.indexOf("référence") !== -1) {
    return "reference";
  }
  return "machine";
}

/**
 * Écrit combien de modèles sont en alerte, avec l'accord correct (jamais « 0 modèle(s) »).
 * @param {number} enAlerte Le nombre de modèles en alerte.
 * @param {number} total Le nombre de modèles comparés.
 * @returns {string} « Aucun modèle sur 6 n'est en alerte. », « 1 modèle sur 6 est en alerte. » ou « 3 modèles sur 6 sont en alerte. ».
 */
export function phraseModelesEnAlerte(enAlerte, total) {
  if (enAlerte === 0) {
    return "Aucun modèle sur " + total + " n'est en alerte.";
  }
  if (enAlerte === 1) {
    return "1 modèle sur " + total + " est en alerte.";
  }
  return enAlerte + " modèles sur " + total + " sont en alerte.";
}

/**
 * Choisit de quel côté d'un repère on écrit son étiquette, pour qu'elle ne sorte jamais du ruban de potentiel.
 * @param {number} position La position du repère sur le ruban, de 0 à 100 (en pourcentage de la largeur).
 * @param {number} marge La part de la largeur, en pourcentage, que prend la moitié de l'étiquette.
 * @returns {string} « gauche » (l'étiquette commence au repère), « droite » (elle finit au repère) ou « centre ».
 */
export function ancrageEtiquette(position, marge) {
  if (position <= marge) {
    return "gauche";
  }
  if (position >= 100 - marge) {
    return "droite";
  }
  return "centre";
}

/**
 * Convertit une valeur en position sur le ruban de potentiel, en pourcentage de sa largeur (borné entre 0 et 100).
 * @param {number} valeur La valeur en cycles.
 * @param {number} maximum La fin de l'échelle (125 cycles).
 * @returns {number} La position, de 0 à 100.
 */
export function pourcentageRuban(valeur, maximum) {
  if (!Number.isFinite(valeur) || maximum <= 0) {
    return 0;
  }
  const brut = (valeur / maximum) * 100;
  return Math.min(Math.max(brut, 0), 100);
}

/**
 * Écrit, pour un moteur encore au-delà du plafond d'entraînement, ce que le plafond explique réellement de l'écart. Les modèles
 * visent une RUL plafonnée à `plafond` cycles : si la vraie RUL vaut 128, le plafond explique au plus 3 cycles de l'écart, pas
 * davantage. Le reste est une vraie erreur du modèle, et le texte le dit. Même calcul dans le Diagnostic et dans le Banc d'essai.
 * @param {number} predite La RUL prédite, en cycles.
 * @param {number} vraie La vraie RUL, en cycles.
 * @param {number} plafond Le plafond d'entraînement (125).
 * @param {Function} formater Écrit un nombre à la française : formater(valeur, decimales) (la fonction `fr` d'outils.js).
 * @returns {string} La phrase, ou "" si la vraie RUL ne dépasse pas le plafond (le plafond n'explique alors rien).
 */
export function phrasePlafond(predite, vraie, plafond, formater) {
  if (!Number.isFinite(predite) || !Number.isFinite(vraie) || !(vraie > plafond)) {
    return "";
  }
  const debut = "Les modèles sont entraînés avec une RUL plafonnée à " + plafond + " cycles, et ce moteur était encore à plus de " + plafond + " cycles de la panne. ";
  const ecart = Math.abs(predite - vraie);
  if (predite >= vraie) {
    return debut + "Ici la prédiction ne sous-estime pas la vraie RUL : le plafond n'explique pas l'écart.";
  }
  // le plafond ne peut pas expliquer plus que « vraie moins plafond » cycles, ni plus que l'écart lui-même
  const part = Math.min(vraie - plafond, ecart);
  const morceau = "le plafond explique au plus " + formater(part, 1) + " cycles de cet écart de " + formater(ecart, 1) + " cycles";
  if (part >= ecart / 2) {
    return debut + "Pour l'essentiel, " + morceau + ".";
  }
  return debut + "Mais " + morceau + " : le reste est une erreur du modèle.";
}
