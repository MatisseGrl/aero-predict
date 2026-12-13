"""Recette V4 avec comptes isolés. Les secrets ne quittent jamais le dossier privé et l'origine choisie."""
import argparse
import collections
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import secrets
import sys
from urllib.parse import urlsplit

import httpx

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "examples" / "Moteurs-Aero-Predict.csv"
PAYLOAD = DATA.read_bytes()
DIGEST = hashlib.sha256(PAYLOAD).hexdigest()
COUNTS = collections.Counter(r["reference"] for r in csv.DictReader(
    io.StringIO(PAYLOAD.decode("utf-8-sig")), delimiter=";"))
REG = "F-QAV4"
PROFILE = dict(id="custom", altitude=11000, mach=0.46, power=99)
COSTS = dict(budget=32500, perLeg=1900)
TICKET = dict(title="Contrôle QA", date="2026-12-18", cost=1250)
ROTATION = dict(day=14, code="ATL", num=701, out="10:30", land="20:10", back="01:00", end="09:30")
LABEL = "initialisation"


def check(ok, detail):
    if not ok:
        raise SystemExit("ÉCHEC / " + LABEL + " / " + detail)


def stage(name):
    global LABEL
    LABEL = name
    print("→", name, flush=True)


def options(ui=False):
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["before", "after"])
    parser.add_argument("base", help="Origine exacte, sans chemin")
    if ui:
        parser.add_argument("--viewport", choices=["mobile", "desktop", "both"], default="both")
    args = parser.parse_args()
    args.base = args.base.rstrip("/")
    u = urlsplit(args.base)
    check(u.hostname and not (u.username or u.password or u.path or u.query or u.fragment)
          and (u.scheme == "https" or (u.scheme == "http" and u.hostname in ("localhost", "127.0.0.1"))),
          "Origine HTTPS requise hors serveur local")
    os.umask(0o077)
    directory = HERE / ".local"
    directory.mkdir(mode=0o700, exist_ok=True)
    directory.chmod(0o700)
    args.path = directory / (hashlib.sha256(args.base.encode()).hexdigest()[:20] + ".json")
    if not args.path.exists():
        check(args.phase == "before" and not ui, "Lancer d’abord recette.py before avec cette origine")
        bag = {"base": args.base}
        for who in ("A", "B"):
            bag[who] = dict(email="apqa-" + secrets.token_hex(12) + "@example.test",
                            password=secrets.token_urlsafe(32) + "aZ9!")
        with args.path.open("x") as f:
            json.dump(bag, f)
    args.bag = json.loads(args.path.read_text())
    check(args.bag["base"] == args.base, "Origine inattendue")
    return args


def save(a):
    tmp = a.path.with_suffix(".tmp")
    tmp.write_text(json.dumps(a.bag))
    tmp.chmod(0o600)
    tmp.replace(a.path)


def digest_state(s):
    return hashlib.sha256(json.dumps(s, sort_keys=True).encode()).hexdigest()


def engine(s, ref):
    return next((e for e in s["engines"].values() if e["ref"] == ref), None)


def own(s, a, who):
    user = s.get("user") or {}
    check(user.get("email") == a.bag[who]["email"] and user.get("kind") == "private",
          "Session privée attendue pour " + who)


def request(client, path, body=None, method=None, status=200, files=None, raw=False):
    method = method or ("GET" if body is None and not files else "POST")
    r = client.request(method, "/api/" + path, json=body, files=files)
    check(r.status_code == status, f"{method} {path} → HTTP {r.status_code} au lieu de {status}")
    if status != 200:
        return
    if path.startswith("auth/") and path != "auth/logout":
        cookie = r.headers.get("set-cookie", "").lower()
        check("httponly" in cookie and "samesite=" in cookie and
              (r.url.scheme != "https" or "secure" in cookie), "Attributs du cookie de session")
    if raw:
        return r.content
    check("application/json" in r.headers.get("content-type", ""), "Réponse JSON attendue pour " + path)
    return r.json()


def auth(a, client, who):
    d = a.bag[who]
    credentials = dict(email=d["email"], password=d["password"])
    if d.get("known"):
        result = request(client, "auth/login", credentials)
    else:
        # Une reprise après une réponse perdue réutilise rigoureusement le même couple.
        result = client.post("/api/auth/register", json=dict(credentials, name="Pilote QA", company="Essai V4 " + who))
        if result.status_code == 409:
            result = request(client, "auth/login", credentials)
        else:
            check(result.status_code == 200, "Inscription HTTP " + str(result.status_code))
            result = result.json()
        own(result, a, who)
        d["known"] = True
        save(a)
    own(result, a, who)
    s = request(client, "state")
    own(s, a, who)
    return s


def validate(s):
    check(len(s["engines"]) == 2 + len(COUNTS), "Nombre de moteurs")
    left, right = engine(s, "QA-NEW"), engine(s, "QA-MAN")
    check(left["source"] == "purchase" and left["n0"] == 0 and left["n"] == 2, "Achat neuf")
    check(right["source"] == "manual" and right["profile"] == PROFILE and right["n0"] == 100
          and right["n"] == 102 and right["price"] == 7890000, "Saisie personnalisée")
    check(s["aircraft"] == [dict(registration=REG, type="Boeing 787-9", left=left["key"], right=right["key"])]
          and s["flights"] == {REG: [ROTATION]}, "Paire et rotation")
    check(len(s["interventions"]) == 1 and dict(TICKET, key=right["key"], status="approved").items()
          <= s["interventions"][0].items() and COSTS.items() <= s["settings"].items(), "Dossier et budget")
    check(len(s["imports"]) == 1 and dict(id=DIGEST, count=len(COUNTS), filename=DATA.name).items()
          <= s["imports"][0].items(), "Métadonnées CSV")
    for ref, count in COUNTS.items():
        e = engine(s, ref)
        check(e["n"] == e["n0"] == count and e["source"] == "csv" and e["import_id"] == DIGEST, ref)
    for e in s["engines"].values():
        n = e["n"]
        check(n == len(e["pred"]) == len(e["series"]) and len(e["members"]) == 5
              and math.isclose(sum(e["members"]) / 5, e["pred"][-1], abs_tol=1e-5), "Prévision LSTM")
        shap = e["series"][str(n)]
        check("11" in shap and len(shap) > 5 and
              math.isclose(e["base"] + sum(shap.values()), e["xgb"], abs_tol=0.002),
              "Décomposition SHAP XGBoost")


def prepare(a, c):
    stage("Compte A privé et reprise")
    s = auth(a, c, "A")
    def update(path, *args, **kw):
        nonlocal s
        own(s, a, "A")
        s = request(c, path, *args, **kw)
        own(s, a, "A")

    stage("Achat neuf et moteur manuel personnalisé")
    if not engine(s, "QA-NEW"):
        update("engines/purchase", dict(model="GEnx-1B", ref="QA-NEW", sn="SN-QA01"))
        check(engine(s, "QA-NEW")["pred"] == [], "Prévision avant premier vol")
    if not engine(s, "QA-MAN"):
        update("engines/manual", dict(model="GEnx-1B", ref="QA-MAN", sn="SN-QA02", price=7890000,
                                      ds=4, n=100, profile=PROFILE))
    left, right = engine(s, "QA-NEW")["key"], engine(s, "QA-MAN")["key"]
    stage("Paire, vols aller-retour et simulation synchronisée")
    if not s["aircraft"]:
        update("aircraft", dict(registration=REG, type="Boeing 787-9", left=left, right=right))
    if not s["flights"][REG]:
        update("flights", dict(ROTATION, registration=REG))
    if s["engines"][left]["n"] == 0:
        update(f"engines/{right}/simulate", {"count": 2})
    if not a.bag.get("checked"):
        update("preflight", dict(registration=REG))
        update(f"engines/{right}/predict", {})
        a.bag["checked"] = True
        save(a)
    stage("Intervention validée et hypothèses budgétaires")
    if not s["interventions"]:
        update("interventions", dict(TICKET, key=right))
    t = s["interventions"][0]
    if t["status"] == "pending":
        check(t["title"] == TICKET["title"] and t["key"] == right, "Dossier inattendu")
        update("interventions/" + t["id"], {"status": "approved"}, method="PATCH")
    if not COSTS.items() <= s["settings"].items():
        update("settings", COSTS, method="PATCH")
    stage("Import CSV fourni, LSTM et contributions SHAP")
    if not s["imports"]:
        update("imports", files={"file": (DATA.name, PAYLOAD, "text/csv")})
    s.pop("created", None)
    validate(s)
    stamp = digest_state(s)
    stage("Déconnexion, accès anonyme refusé, reconnexion et comparaison intégrale")
    request(c, "auth/logout", {})
    check(request(c, "session")["user"] is None, "Session résiduelle")
    request(c, "state", status=401)
    s = auth(a, c, "A")
    check(digest_state(s) == stamp, "État altéré après reconnexion")
    stage("Compte B vide, fichier et relevés du compte A inaccessibles")
    with client(a) as other:
        b = auth(a, other, "B")
        check(not any(b[k] for k in ("engines", "aircraft", "flights", "imports", "interventions"))
              and b["user"]["id"] != s["user"]["id"] and b["settings"]["budget"] != COSTS["budget"], "Isolation B")
        request(other, f"imports/{DIGEST}/file", status=404)
        request(other, f"engines/{right}/readings.csv", status=404)
        request(other, "auth/logout", {})
    cookie = next(k for k in c.cookies.jar if k.name.endswith("ap_session"))
    a.bag.update(stamp=stamp, cookie=[cookie.name, cookie.value], key=right)
    save(a)


def client(a):
    return httpx.Client(base_url=a.base, timeout=100, follow_redirects=False,
                        headers={"Origin": a.base, "Sec-Fetch-Site": "same-origin"})


def main():
    a = options()
    stage("V4 / santé, catalogue, session anonyme et exemple officiel")
    with client(a) as c:
        h = request(c, "health")
        check(h["ok"] and h["version"] == 4, "Version ou santé inattendue")
        if a.base.startswith("https://"):
            check(h.get("storage") == "azure-blob" and h.get("boot_id"), "Stockage Azure ou boot_id manquant")
        if h.get("boot_id") and a.phase == "after":
            check(a.bag.get("boot_id") and a.bag["boot_id"] != h["boot_id"], "Redémarrage non constaté")
            print("OK changement de boot_id · stockage", h["storage"])
        check(len(request(c, "catalog")["products"]) >= 5 and request(c, "session")["user"] is None,
              "Catalogue ou session")
        check(request(c, "example.csv", raw=True) == PAYLOAD, "Exemple non identique")
        if a.phase == "before":
            prepare(a, c)
            a.bag["boot_id"] = h.get("boot_id")
            save(a)
        else:
            check("cookie" in a.bag, "Phase before incomplète")
            c.cookies.set(*a.bag["cookie"])
        stage("Session conservée sans nouvelle connexion et état intégral")
        own(request(c, "session"), a, "A")
        s = request(c, "state")
        own(s, a, "A")
        validate(s)
        check(digest_state(s) == a.bag["stamp"], "Empreinte de l’état différente")
        stage("Restitution octet par octet du CSV et export des 102 relevés")
        check(request(c, f"imports/{DIGEST}/file", raw=True) == PAYLOAD, "Octets CSV différents")
        rows = request(c, f"engines/{a.bag['key']}/readings.csv", raw=True).decode("utf-8-sig").splitlines()
        check(len(rows) == 103 and rows[-1].startswith("102;simulation;"), "Relevés incomplets")
        if a.phase == "after":
            stage("Connexion indépendante après redémarrage, comparaison et déconnexion")
            with client(a) as fresh:
                check(digest_state(auth(a, fresh, "A")) == a.bag["stamp"], "État altéré")
                request(fresh, "auth/logout", {})
                check(request(fresh, "session")["user"] is None, "Session résiduelle")
            own(request(c, "session"), a, "A")
        print(f"OK API {a.phase} · 5 moteurs · {sum(COUNTS.values())} lignes importées · {len(PAYLOAD)} octets · SHA256 {DIGEST}")


def run(fn):
    try:
        fn()
    except Exception as exc:
        # Les messages bruts de Playwright et HTTP peuvent contenir des identifiants.
        print("ÉCHEC /", LABEL, "/", type(exc).__name__, file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    run(main)
