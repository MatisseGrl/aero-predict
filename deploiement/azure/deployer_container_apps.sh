#!/usr/bin/env bash
# Déploiement de l'API Aero Predict sur Azure Container Apps (compte Azure for Students).
#
# STATUT : ce script n'a JAMAIS été exécuté (aucune commande `az` n'a été lancée au moment de l'écrire) ; les options
# de `az containerapp` ci-dessous sont à contrôler au premier lancement (`az containerapp up --help`).
#
# Principe : l'image est construite DANS Azure (`az containerapp up --source .` envoie le dépôt, avec son Dockerfile, à
# Azure Container Registry qui construit l'image) : le moteur Docker n'a pas besoin de tourner sur la machine.
# L'interface web statique est hébergée à part (Vercel) et appelle cette API : son adresse exacte est donc la seule
# origine CORS autorisée.
#
# Variables À FOURNIR (le script refuse de partir si l'une manque) :
#   AZURE_GROUPE_RESSOURCES   groupe de ressources (créé s'il n'existe pas)
#   AZURE_REGION              région (par exemple francecentral ; selon les régions autorisées par l'abonnement étudiant)
#   AZURE_APPLICATION         nom de l'application Container Apps
#   ORIGINE_VERCEL            adresse exacte de l'interface, sans barre finale (https://mon-interface.vercel.app)
# Variable SECRÈTE, lue dans l'environnement de la session et jamais écrite dans le dépôt :
#   AERO_PREDICT_CLE_SUPERVISION   clé qui protège /supervision/... (stockée comme SECRET Azure, lue par l'application
#                                  via « secretref: »). Générer par exemple : export AERO_PREDICT_CLE_SUPERVISION=$(openssl rand -hex 24)
#
# Usage, depuis la racine du dépôt, après `az login` :
#   bash deploiement/azure/deployer_container_apps.sh          # affiche le plan, demande confirmation
#   bash deploiement/azure/deployer_container_apps.sh --oui    # sans confirmation
set -euo pipefail

CONFIRMER=1
for argument in "$@"; do
    case "$argument" in
        --oui) CONFIRMER=0 ;;
        *) echo "Option inconnue : $argument (seule --oui existe)." >&2; exit 2 ;;
    esac
done

# --- 1. Les variables obligatoires : refus clair si l'une manque (avant tout appel à az) ---
MANQUANTES=""
for nom in AZURE_GROUPE_RESSOURCES AZURE_REGION AZURE_APPLICATION ORIGINE_VERCEL AERO_PREDICT_CLE_SUPERVISION; do
    if [ -z "${!nom:-}" ]; then
        MANQUANTES="$MANQUANTES $nom"
    fi
done
if [ -n "$MANQUANTES" ]; then
    echo "Refus : variable(s) d'environnement manquante(s) :$MANQUANTES" >&2
    echo "Voir l'en-tête de ce script pour leur rôle. Rien n'a été déployé." >&2
    exit 1
fi

# une clé de moins de 16 caractères est refusée par l'API (elle compterait comme non configurée)
if [ "${#AERO_PREDICT_CLE_SUPERVISION}" -lt 16 ]; then
    echo "Refus : AERO_PREDICT_CLE_SUPERVISION doit faire au moins 16 caractères (par exemple : openssl rand -hex 24)." >&2
    exit 1
fi

# l'origine doit être une adresse exacte https, sans barre finale ni joker (sinon le CORS ne la reconnaîtrait pas)
case "$ORIGINE_VERCEL" in
    https://*/*|*"*"*) echo "Refus : ORIGINE_VERCEL doit être une origine exacte, sans chemin ni joker (https://mon-interface.vercel.app)." >&2; exit 1 ;;
    https://*) ;;
    *) echo "Refus : ORIGINE_VERCEL doit commencer par https://." >&2; exit 1 ;;
esac

# --- 2. Les outils nécessaires ---
for outil in az python3 git; do
    if ! command -v "$outil" >/dev/null 2>&1; then
        echo "Refus : la commande « $outil » est introuvable." >&2
        exit 1
    fi
done
if [ ! -f Dockerfile ] || [ ! -d api ]; then
    echo "Refus : lancer ce script depuis la racine du dépôt (Dockerfile et api/ attendus)." >&2
    exit 1
fi

COMMIT="$(git rev-parse --short HEAD 2>/dev/null || echo inconnu)"
PORT_CIBLE=7860

# --- 3. Le plan, puis la confirmation ---
echo "Déploiement prévu sur Azure Container Apps :"
echo "  groupe de ressources : $AZURE_GROUPE_RESSOURCES"
echo "  région               : $AZURE_REGION"
echo "  application          : $AZURE_APPLICATION"
echo "  port cible           : $PORT_CIBLE (entrée externe)"
echo "  ressources           : 1 vCPU, 2 Gi, UNE réplique minimum"
echo "  origine CORS         : $ORIGINE_VERCEL"
echo "  commit               : $COMMIT"
# Une réplique minimum = l'application tourne en permanence et consomme du crédit étudiant (à surveiller dans le portail
# Azure) ; en contrepartie, pas de démarrage à froid de PyTorch devant le jury.
echo "  coût                 : une réplique toujours allumée consomme du crédit Azure for Students"
# `az containerapp up --source .` crée aussi un registre de conteneurs (ACR) et un environnement Container Apps dans le
# groupe : l'ACR (niveau Basic) est facturé tant qu'il existe, même si l'application est arrêtée.
echo "  registre ACR         : sera créé dans le groupe (niveau Basic, facturé tant qu'il existe : à supprimer après la soutenance)"
if [ "$CONFIRMER" -eq 1 ]; then
    printf "Lancer le déploiement ? [o/N] "
    read -r reponse
    case "$reponse" in
        o|O|oui|OUI) ;;
        *) echo "Abandon : rien n'a été déployé."; exit 1 ;;
    esac
fi

# FORWARDED_ALLOW_IPS : la liste des adresses de CONFIANCE pour X-Forwarded-For. Jamais « * » : avec « * », uvicorn lit
# l'élément le plus à GAUCHE de l'en-tête, c'est-à-dire celui que le CLIENT écrit lui-même, et n'importe qui contournerait
# la limitation de débit en forgeant l'en-tête (et ferait gonfler la mémoire du limiteur). Avec des plages CIDR (ici les
# réseaux privés), uvicorn lit l'en-tête depuis la DROITE en sautant les adresses de confiance, donc l'adresse que le proxy
# a ajoutée lui-même. À VÉRIFIER AU DÉPLOIEMENT : l'entrée d'Azure Container Apps est un proxy Envoy qui ajoute l'adresse
# du client à droite de X-Forwarded-For et se connecte au conteneur depuis une adresse privée ; si ce n'était pas le cas,
# tous les clients compteraient pour une seule adresse (limite trop sévère, jamais trop laxiste).
TRANSMISSION_DE_CONFIANCE="10.0.0.0/8,172.16.0.0/12,192.168.0.0/16,100.64.0.0/10"

# --- 4. Construction de l'image dans Azure et création de l'application ---
# Les variables NON secrètes sont données dès cet appel : l'image n'est jamais en ligne sans elles, même si une étape
# suivante échoue. (L'image est de toute façon en environnement « production » par son Dockerfile : sans clé de
# supervision valide, la supervision répond 503.) Cette étape crée aussi un registre de conteneurs (ACR) dans le groupe.
az containerapp up \
    --name "$AZURE_APPLICATION" \
    --resource-group "$AZURE_GROUPE_RESSOURCES" \
    --location "$AZURE_REGION" \
    --source . \
    --ingress external \
    --target-port "$PORT_CIBLE" \
    --env-vars \
        "AERO_PREDICT_ENVIRONNEMENT=production" \
        "AERO_PREDICT_ORIGINES_CORS=$ORIGINE_VERCEL" \
        "AERO_PREDICT_LIMITE_PAR_MINUTE=600" \
        "FORWARDED_ALLOW_IPS=$TRANSMISSION_DE_CONFIANCE" \
        "AERO_PREDICT_COMMIT=$COMMIT"

# --- 5. La clé de supervision : un SECRET Azure, puis une variable qui le référence (« secretref: ») ---
# La clé ne doit pas apparaître dans la liste des processus (`ps`) : on l'écrit avec `printf` (commande intégrée au shell,
# donc sans processus externe) dans un fichier temporaire réservé à l'utilisateur, effacé à la sortie quoi qu'il arrive.
FICHIER_SECRET="$(mktemp)"
trap 'rm -f "$FICHIER_SECRET"' EXIT
chmod 600 "$FICHIER_SECRET"
printf 'cle-supervision=%s' "$AERO_PREDICT_CLE_SUPERVISION" > "$FICHIER_SECRET"
# NON VÉRIFIÉ : la syntaxe « --secrets @fichier » de l'Azure CLI est à confirmer par `az containerapp secret set --help`
# au premier lancement (sinon, adapter cette ligne ; ne jamais remettre la clé en argument visible).
az containerapp secret set \
    --name "$AZURE_APPLICATION" \
    --resource-group "$AZURE_GROUPE_RESSOURCES" \
    --secrets "@$FICHIER_SECRET"

# --- 6. Ressources, réplique minimum et clé de supervision ---
az containerapp update \
    --name "$AZURE_APPLICATION" \
    --resource-group "$AZURE_GROUPE_RESSOURCES" \
    --cpu 1.0 \
    --memory 2.0Gi \
    --min-replicas 1 \
    --max-replicas 1 \
    --set-env-vars "AERO_PREDICT_CLE_SUPERVISION=secretref:cle-supervision"

# --- 7. Vérification de bout en bout sur l'adresse publique ---
ADRESSE="$(az containerapp show \
    --name "$AZURE_APPLICATION" \
    --resource-group "$AZURE_GROUPE_RESSOURCES" \
    --query properties.configuration.ingress.fqdn \
    --output tsv)"
echo "Application en ligne : https://$ADRESSE"
# On attend (30 essais de 10 s au plus) que la NOUVELLE révision soit active : /sante doit annoncer l'environnement
# « production » avec une supervision à clé exigée (la clé n'est lue qu'à partir de la révision qui porte le secret).
ACTIVE=0
for essai in $(seq 1 30); do
    SANTE="$(python3 -c "import sys, urllib.request; sys.stdout.write(urllib.request.urlopen(sys.argv[1], timeout=8).read().decode())" "https://$ADRESSE/sante" 2>/dev/null || true)"
    if printf '%s' "$SANTE" | grep -q '"environnement": *"production"' && printf '%s' "$SANTE" | grep -q '"supervision": *"clé exigée"'; then
        ACTIVE=1
        break
    fi
    echo "Révision pas encore active (essai $essai/30)..."
    sleep 10
done
if [ "$ACTIVE" -ne 1 ]; then
    echo "Échec : /sante n'annonce pas « production » avec une supervision à clé exigée après 5 minutes." >&2
    exit 1
fi
# la clé de supervision est lue par le script dans AERO_PREDICT_CLE_SUPERVISION (jamais passée en argument)
python3 scripts/verifier_api.py --url "https://$ADRESSE" --securite --origine-autorisee "$ORIGINE_VERCEL"
