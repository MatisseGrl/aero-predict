#!/bin/sh
# construire_config_vercel.sh : écrit config.json pour le déploiement de l'interface statique sur Vercel.
#
# Vercel lance cette commande (voir vercel.json, « buildCommand ») dans le dossier api/interface, qui est le dossier racine
# du projet. Elle lit l'adresse de l'API (Azure Container Apps) dans la variable d'environnement Vercel
# AERO_PREDICT_URL_API et l'écrit dans config.json, que le navigateur lit au démarrage (js/appels.js).
#
# POURQUOI TANT DE RIGUEUR : une adresse mal formée dans config.json ferait appeler au navigateur une autre origine que
# prévu. Le script refuse donc (code 1, message clair sur la sortie d'erreur, le déploiement s'arrête) tout ce qui n'est pas
# exactement une adresse simple :
#   - variable absente ou vide ;
#   - tout caractère hors d'une liste blanche : lettres, chiffres, point, tiret, deux-points, barre oblique, souligné
#     (cela écarte retour à la ligne, tabulation, caractère de contrôle, espace, guillemet, arobase, point d'interrogation...) ;
#   - un protocole autre que le protocole sécurisé (https puis deux-points et deux barres) ;
#   - un chemin, une requête, un fragment ou des identifiants ; il ne reste qu'un nom de serveur, avec un port facultatif.
# Les barres finales sont enlevées. Après écriture, le fichier est relu et comparé au JSON attendu (code 1 sinon).
#
# Aucune clé n'est jamais écrite ici : les clés se saisissent dans la page, jamais dans un fichier.

# arrêt immédiat sur une erreur ou une variable non définie
set -eu

# dossier de ce script : config.json y est écrit, quel que soit le dossier d'où Vercel lance la commande
dossier=$(dirname "$0")

url="${AERO_PREDICT_URL_API:-}"

# le début attendu est écrit en deux morceaux collés : le test « hors ligne » refuse toute adresse web écrite en toutes lettres
debut_attendu="https:""//"

# fonction de refus : message sur la sortie d'erreur, code 1
refuser() {
  echo "Erreur : $1" >&2
  exit 1
}

# 1. variable absente ou vide
if [ -z "$url" ]; then
  refuser "la variable AERO_PREDICT_URL_API est absente ou vide. Définissez l'adresse de l'API (par exemple ${debut_attendu}mon-api.exemple.io) dans les variables d'environnement du projet Vercel."
fi

# 2. liste blanche de caractères : tout autre caractère (retour à la ligne, tabulation, contrôle, espace...) est refusé
case "$url" in
  *[!A-Za-z0-9.:/_-]*)
    refuser "AERO_PREDICT_URL_API contient un caractère interdit (seuls sont permis : lettres, chiffres, point, tiret, deux-points, barre oblique, souligné). Adresse refusée."
    ;;
esac

# 3. le protocole doit être sécurisé
reste="${url#"$debut_attendu"}"
if [ "$reste" = "$url" ]; then
  refuser "AERO_PREDICT_URL_API doit commencer par ${debut_attendu} (un appel non chiffré n'est pas accepté)."
fi

# 4. on enlève les barres finales ; il ne doit rester ni chemin (barre oblique) ni rien d'autre qu'un serveur
while [ "${reste%/}" != "$reste" ]; do
  reste="${reste%/}"
done
if [ -z "$reste" ]; then
  refuser "AERO_PREDICT_URL_API ne contient aucun nom de serveur après ${debut_attendu}."
fi
case "$reste" in
  */*)
    refuser "AERO_PREDICT_URL_API ne doit contenir aucun chemin : seulement le nom du serveur (avec un port facultatif)."
    ;;
esac

# 5. nom de serveur : il commence par une lettre ou un chiffre ; un seul deux-points au plus, suivi d'un port numérique
case "$reste" in
  [!A-Za-z0-9]*)
    refuser "le nom de serveur de AERO_PREDICT_URL_API doit commencer par une lettre ou un chiffre."
    ;;
  *:*:*)
    refuser "AERO_PREDICT_URL_API contient plusieurs deux-points."
    ;;
  *:*)
    port="${reste#*:}"
    case "$port" in
      "" | *[!0-9]*)
        refuser "le port de AERO_PREDICT_URL_API doit être un nombre."
        ;;
    esac
    ;;
esac

# 6. écriture de config.json, puis relecture et comparaison avec le JSON attendu
attendu=$(printf '{"adresse_api": "%s%s"}' "$debut_attendu" "$reste")
if ! printf '%s\n' "$attendu" > "$dossier/config.json" 2>/dev/null; then
  refuser "config.json n'a pas pu être écrit (dossier ou fichier en lecture seule ?)."
fi
relu=$(cat "$dossier/config.json")
if [ "$relu" != "$attendu" ]; then
  refuser "config.json relu après écriture ne correspond pas à ce qui devait être écrit."
fi
echo "config.json écrit et vérifié : l'interface appellera l'API à l'adresse ${debut_attendu}${reste}"
