#!/bin/zsh
# L'application écoute uniquement sur cet ordinateur.
set -eu
cd -- "${0:A:h}"
umask 077
export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1
port=${AP_PORT:-18765}
url="http://127.0.0.1:$port"

healthy() {
    curl -fsS --max-time 2 "$url/api/health" 2>/dev/null | grep -q '"Aero Predict"'
}
if healthy; then
    [[ "${AP_NO_BROWSER:-0}" == 1 ]] || open "$url/"
    exit 0
fi

if nc -z 127.0.0.1 "$port" 2>/dev/null; then
    echo "Le port $port est utilisé par un autre service ou Aero Predict démarre déjà. Réessayez dans quelques instants."
    exit 1
fi

# Réutiliser un environnement déjà installé si toutes les dépendances sont disponibles.
python_bin=''
for candidate in "${AP_PYTHON:-}" "$PWD/.venv/bin/python" "$PWD/../.venv/bin/python"; do
    if [[ -x "$candidate" ]] && "$candidate" -c 'import sys; assert sys.version_info[:2]==(3,13); import fastapi,uvicorn,multipart,numpy,pandas,xgboost,torch' 2>/dev/null; then
        python_bin="$candidate"
        break
    fi
done
if [[ -z "$python_bin" ]]; then
    echo "Installation locale des dépendances de calcul. La première ouverture peut prendre plusieurs minutes."
    if command -v uv >/dev/null; then
        uv venv --python 3.13 --allow-existing .venv
        uv pip install --python .venv/bin/python -r requirements.txt
    elif command -v python3.13 >/dev/null; then
        python3.13 -m venv .venv
        .venv/bin/python -m pip install -r requirements.txt
    else
        echo "Installez Python 3.13 (python.org) ou uv puis relancez ce fichier."
        exit 1
    fi
    python_bin="$PWD/.venv/bin/python"
fi

echo "Aero Predict — $url — Gardez cette fenêtre ouverte. Ctrl+C pour arrêter."
# Sur Mac, les deux bibliothèques de calcul doivent charger le même OpenMP.
torch_lib=$("$python_bin" -c 'import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec("torch").origin).parent / "lib")')
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
DYLD_LIBRARY_PATH="$torch_lib${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}" "$python_bin" -m uvicorn server.main:app --host 127.0.0.1 --port "$port" --no-proxy-headers &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' EXIT
while kill -0 "$pid" 2>/dev/null; do
    if healthy; then
        [[ "${AP_NO_BROWSER:-0}" == 1 ]] || open "$url/"
        break
    fi
    sleep 0.4
done
wait "$pid"
