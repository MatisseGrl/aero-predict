#!/usr/bin/env bash
# Déploiement de l'API Aero Predict sur Azure Container Apps (compte Azure for Students).
#
# STATUT : le chemin par défaut a été lancé le 2026-12-10 (abonnement Azure for Students, région spaincentral) et s'est
# arrêté à la construction (refusée, voir ci-dessous). La mise en ligne du 2026-12-10 a été faite avec les commandes de
# la branche --docker-local, lancées une à une ; le script ENTIER, dans sa forme actuelle, n'a pas été relancé depuis.
#
# Principe par défaut : l'image est construite DANS Azure (`az containerapp up --source .` envoie le dépôt, avec son
# Dockerfile, à Azure Container Registry qui construit l'image) : le moteur Docker n'a pas besoin de tourner sur la machine.
# CONSTAT du 2026-12-10 : un abonnement Azure for Students refuse cette construction (erreur « TasksOperationsNotAllowed »,
# ACR Tasks non permis). Avec --docker-local, l'image est construite sur la machine par Docker (plateforme linux/amd64),
# poussée dans le registre, puis l'application est créée à partir de cette image ; elle lit le registre avec une identité
# managée dédiée (aucun mot de passe de registre). Il faut alors Docker lancé et la variable AZURE_REGISTRE.
# AUTRE CONSTAT du 2026-12-10 : sur cet abonnement, l'environnement Container Apps est créé en mode « Express », qui
# refuse l'identité « système » (ExpressSystemAssignedIdentityNotSupported) et une destination de journaux
# (ExpressAzureMonitorLogDestNotSupported) : la branche --docker-local crée donc une identité « utilisateur » et un
# environnement sans destination de journaux (les journaux se lisent avec `az containerapp logs show`).
# L'interface web statique est hébergée à part (Vercel) et appelle cette API : son adresse exacte est donc la seule
# origine CORS autorisée.
#
# Variables À FOURNIR (le script refuse de partir si l'une manque) :
#   AZURE_GROUPE_RESSOURCES   groupe de ressources (créé s'il n'existe pas)
#   AZURE_REGION              région (par exemple francecentral ; selon les régions autorisées par l'abonnement étudiant)
#   AZURE_APPLICATION         nom de l'application Container Apps
#   ORIGINE_VERCEL            adresse exacte de l'interface, sans barre finale (https://mon-interface.vercel.app)
# Variable de plus avec --docker-local :
#   AZURE_REGISTRE            nom du registre de conteneurs (lettres et chiffres, unique dans Azure ; créé s'il n'existe pas)
# Variable SECRÈTE, lue dans l'environnement de la session et jamais écrite dans le dépôt :
#   AERO_PREDICT_CLE_SUPERVISION   clé qui protège /supervision/... (stockée comme SECRET Azure, lue par l'application
#                                  via « secretref: »). Générer par exemple : export AERO_PREDICT_CLE_SUPERVISION=$(openssl rand -hex 24)
#
# Usage, depuis la racine du dépôt, après `az login` :
#   bash deploiement/azure/deployer_container_apps.sh          # affiche le plan, demande confirmation
#   bash deploiement/azure/deployer_container_apps.sh --oui    # sans confirmation
#   bash deploiement/azure/deployer_container_apps.sh --docker-local   # image construite ici par Docker (Azure for Students)
set -euo pipefail

CONFIRMER=1
DOCKER_LOCAL=0
for argument in "$@"; do
    case "$argument" in
        --oui) CONFIRMER=0 ;;
        --docker-local) DOCKER_LOCAL=1 ;;
        *) echo "Option inconnue : $argument (options : --oui, --docker-local)." >&2; exit 2 ;;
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

# le registre doit être nommé quand l'image est construite sur la machine (on pousse dedans)
if [ "$DOCKER_LOCAL" -eq 1 ] && [ -z "${AZURE_REGISTRE:-}" ]; then
    echo "Refus : avec --docker-local, la variable AZURE_REGISTRE (nom du registre de conteneurs) est obligatoire." >&2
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
if [ "$DOCKER_LOCAL" -eq 1 ]; then
    # Docker doit être installé ET son moteur lancé (docker info échoue sinon)
    if ! command -v docker >/dev/null 2>&1 || ! docker info >/dev/null 2>&1; then
        echo "Refus : --docker-local demande Docker installé et lancé (docker info ne répond pas)." >&2
        exit 1
    fi
fi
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
if [ "$DOCKER_LOCAL" -eq 1 ]; then
    echo "  image                : construite sur cette machine par Docker (linux/amd64), poussée dans le registre $AZURE_REGISTRE"
else
    echo "  image                : construite dans Azure (ACR Tasks ; refusé par Azure for Students : utiliser --docker-local)"
fi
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
# a ajoutée lui-même. VÉRIFIÉ le 2026-12-10 (les 30 dernières lignes d'accès du conteneur portent une adresse publique, aucune privée) : l'entrée d'Azure Container Apps est un proxy Envoy qui ajoute l'adresse
# du client à droite de X-Forwarded-For et se connecte au conteneur depuis une adresse privée ; si ce n'était pas le cas,
# tous les clients compteraient pour une seule adresse (limite trop sévère, jamais trop laxiste).
TRANSMISSION_DE_CONFIANCE="10.0.0.0/8,172.16.0.0/12,192.168.0.0/16,100.64.0.0/10"

# --- 4. Construction de l'image dans Azure et création de l'application ---
# Les variables NON secrètes sont données dès cet appel : l'image n'est jamais en ligne sans elles, même si une étape
# suivante échoue. (L'image est de toute façon en environnement « production » par son Dockerfile : sans clé de
# supervision valide, la supervision répond 503.) Cette étape crée aussi un registre de conteneurs (ACR) dans le groupe.
if [ "$DOCKER_LOCAL" -eq 0 ]; then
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
else
    # --- 4 bis. Construction sur la machine (Azure for Students refuse ACR Tasks) ---
    # a) le groupe, le registre et l'environnement Container Apps : créés seulement s'ils n'existent pas
    az group create --name "$AZURE_GROUPE_RESSOURCES" --location "$AZURE_REGION" --output none
    if ! az acr show --name "$AZURE_REGISTRE" --resource-group "$AZURE_GROUPE_RESSOURCES" --output none 2>/dev/null; then
        az acr create --name "$AZURE_REGISTRE" --resource-group "$AZURE_GROUPE_RESSOURCES" --location "$AZURE_REGION" --sku Basic --output none
    fi
    ENVIRONNEMENT="${AZURE_APPLICATION}-env"  # le nom que `az containerapp up` donne lui aussi à l'environnement
    if ! az containerapp env show --name "$ENVIRONNEMENT" --resource-group "$AZURE_GROUPE_RESSOURCES" --output none 2>/dev/null; then
        # sans destination de journaux : le mode « Express » de l'abonnement étudiant refuse Log Analytics
        az containerapp env create --name "$ENVIRONNEMENT" --resource-group "$AZURE_GROUPE_RESSOURCES" --location "$AZURE_REGION" --logs-destination none --output none
    fi
    # l'identité managée « utilisateur » qui lira le registre (rôle AcrPull) : créée et autorisée seulement si elle manque
    IDENTITE="${AZURE_APPLICATION}-tirage"
    if ! az identity show --name "$IDENTITE" --resource-group "$AZURE_GROUPE_RESSOURCES" --output none 2>/dev/null; then
        az identity create --name "$IDENTITE" --resource-group "$AZURE_GROUPE_RESSOURCES" --location "$AZURE_REGION" --output none
    fi
    ID_IDENTITE="$(az identity show --name "$IDENTITE" --resource-group "$AZURE_GROUPE_RESSOURCES" --query id --output tsv)"
    PRINCIPAL_IDENTITE="$(az identity show --name "$IDENTITE" --resource-group "$AZURE_GROUPE_RESSOURCES" --query principalId --output tsv)"
    ID_REGISTRE="$(az acr show --name "$AZURE_REGISTRE" --resource-group "$AZURE_GROUPE_RESSOURCES" --query id --output tsv)"
    # l'identité vient d'être créée : Azure met parfois quelques secondes à la connaître, d'où les 6 essais espacés de 10 s
    ROLE_DONNE=0
    for essai in 1 2 3 4 5 6; do
        if az role assignment create --assignee-object-id "$PRINCIPAL_IDENTITE" --assignee-principal-type ServicePrincipal --role AcrPull --scope "$ID_REGISTRE" --output none 2>/dev/null; then
            ROLE_DONNE=1
            break
        fi
        sleep 10
    done
    if [ "$ROLE_DONNE" -ne 1 ]; then
        echo "Échec : le rôle AcrPull n'a pas pu être donné à l'identité $IDENTITE sur le registre $AZURE_REGISTRE." >&2
        exit 1
    fi
    # b) l'image : construite pour linux/amd64 (la machine peut être un Mac arm64), étiquetée par le commit, puis poussée
    SERVEUR_REGISTRE="$(az acr show --name "$AZURE_REGISTRE" --resource-group "$AZURE_GROUPE_RESSOURCES" --query loginServer --output tsv)"
    IMAGE="$SERVEUR_REGISTRE/$AZURE_APPLICATION:$COMMIT"
    docker buildx build --platform linux/amd64 --build-arg "COMMIT=$COMMIT" --tag "$IMAGE" --load .
    az acr login --name "$AZURE_REGISTRE"
    docker push "$IMAGE"
    # c) l'application : créée avec l'identité managée « utilisateur » qui lit le registre (aucun mot de passe de registre,
    #    et pas d'identité « système », refusée en mode Express), ou mise à jour sur la nouvelle image si elle existe déjà.
    #    Les variables non secrètes sont données dès la création.
    if az containerapp show --name "$AZURE_APPLICATION" --resource-group "$AZURE_GROUPE_RESSOURCES" --output none 2>/dev/null; then
        az containerapp update \
            --name "$AZURE_APPLICATION" \
            --resource-group "$AZURE_GROUPE_RESSOURCES" \
            --image "$IMAGE" \
            --set-env-vars \
                "AERO_PREDICT_ENVIRONNEMENT=production" \
                "AERO_PREDICT_ORIGINES_CORS=$ORIGINE_VERCEL" \
                "AERO_PREDICT_LIMITE_PAR_MINUTE=600" \
                "FORWARDED_ALLOW_IPS=$TRANSMISSION_DE_CONFIANCE" \
                "AERO_PREDICT_COMMIT=$COMMIT" \
            --output none
    else
        az containerapp create \
            --name "$AZURE_APPLICATION" \
            --resource-group "$AZURE_GROUPE_RESSOURCES" \
            --environment "$ENVIRONNEMENT" \
            --image "$IMAGE" \
            --registry-server "$SERVEUR_REGISTRE" \
            --registry-identity "$ID_IDENTITE" \
            --user-assigned "$ID_IDENTITE" \
            --ingress external \
            --target-port "$PORT_CIBLE" \
            --cpu 1.0 \
            --memory 2.0Gi \
            --min-replicas 1 \
            --max-replicas 1 \
            --env-vars \
                "AERO_PREDICT_ENVIRONNEMENT=production" \
                "AERO_PREDICT_ORIGINES_CORS=$ORIGINE_VERCEL" \
                "AERO_PREDICT_LIMITE_PAR_MINUTE=600" \
                "FORWARDED_ALLOW_IPS=$TRANSMISSION_DE_CONFIANCE" \
                "AERO_PREDICT_COMMIT=$COMMIT" \
            --output none
    fi
fi

# --- 5. La clé de supervision : un SECRET Azure, puis une variable qui le référence (« secretref: ») ---
# La clé ne doit pas apparaître dans la liste des processus (`ps`) : on l'écrit avec `printf` (commande intégrée au shell,
# donc sans processus externe) dans un fichier temporaire réservé à l'utilisateur, effacé à la sortie quoi qu'il arrive.
FICHIER_SECRET="$(mktemp)"
trap 'rm -f "$FICHIER_SECRET"' EXIT
chmod 600 "$FICHIER_SECRET"
printf 'cle-supervision=%s' "$AERO_PREDICT_CLE_SUPERVISION" > "$FICHIER_SECRET"
# La syntaxe « --secrets @fichier » a été utilisée avec succès le 2026-12-10 (Azure CLI 2.94.1) : le secret « cle-supervision »
# est bien créé, et /sante annonce ensuite « supervision : clé exigée ». Ne jamais remettre la clé en argument visible.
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
