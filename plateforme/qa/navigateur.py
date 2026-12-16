"""Parcours Chrome. Aucun accès à une flotte partagée ni écriture métier."""
import re
from urllib.parse import urlsplit

from playwright.sync_api import sync_playwright, expect
from recette import DATA, PAYLOAD, REG, check, options, run, stage

PUBLIC = ("mission equipe parcours recherche marche architecture technique "
          "technique/signaux technique/modeles technique/resultats demo demo/entretien demo/valeur "
          "technique/indicateurs technique/tests technique/limites transmission capteurs guide sources").split()
PRIVATE = "flotte moteurs ajouter avions maintenance budget finances comparateur historique alertes reglages".split()
EXAMPLES = {"entretien": ["1-100"], "valeur": ["1-82", "2-232"]}


def visit(browser, a, mobile):
    name = "mobile" if mobile else "desktop"
    def log(step):
        stage(name + " · " + step)

    ctx = browser.new_context(viewport=dict(width=390, height=844) if mobile else dict(width=1440, height=920),
                              has_touch=mobile, is_mobile=mobile, reduced_motion="reduce",
                              accept_downloads=True, locale="fr-FR", service_workers="block")
    p = ctx.new_page()
    p.set_default_timeout(12000)
    p.set_default_navigation_timeout(90000)
    failures, predictions = [], set()
    allowed = {"/api/demo/" + key + "/predict" for pair in EXAMPLES.values() for key in pair}
    def guard(route):
        req = route.request
        path = urlsplit(req.url).path
        if not req.url.startswith(a.base + "/") or (req.method != "GET" and not (
                req.method == "POST" and req.headers.get("origin") == a.base
                and path in allowed | {"/api/auth/login", "/api/auth/logout"})):
            failures.append("requête inattendue")
            route.abort()
        else:
            route.continue_()
    def response(r):
        if r.status >= 400:
            failures.append("HTTP " + str(r.status))
        if r.status == 200 and urlsplit(r.url).path in allowed:
            predictions.add(urlsplit(r.url).path.split("/")[-2])
    ctx.route("**/*", guard)
    p.on("pageerror", lambda _: failures.append("exception JavaScript"))
    p.on("console", lambda m: failures.append("console.error") if m.type == "error" else None)
    p.on("response", response)
    p.on("requestfailed", lambda _: failures.append("requête réseau en échec"))

    def layout(label):
        p.wait_for_timeout(65)
        check(not failures, label + " / " + ", ".join(failures))
        overflow = p.evaluate("""() => Math.max(document.documentElement.scrollWidth-document.documentElement.clientWidth,
            ...Array.from(document.querySelectorAll('#app .workspace,#app .region')).map(e=>e.scrollWidth-e.clientWidth))""")
        check(overflow <= 1, label + " / débordement horizontal " + str(overflow) + " px")

    def navigate(path):
        p.evaluate("path => go(path)", path)
        p.wait_for_function("path=>location.hash==='#'+path", arg=path)
        if path.startswith("app/"):
            p.locator("#app .region").wait_for()
        else:
            p.locator('[data-page="' + path + '"]').wait_for()
        layout(path.split("/")[:2][-1])

    def press(el):
        (el.tap if mobile else el.click)()

    def action(cmd):
        press(p.locator('[data-ae="' + cmd + '"]:visible').first)

    def download(cmd, marker):
        with p.expect_download(timeout=45000) as waiting:
            if cmd == "scores":
                press(p.locator("#exportScores"))
            else:
                action(cmd)
        blob = waiting.value.path().read_bytes()
        check(marker in blob and len(blob) > 80, "Export " + cmd)
        return blob

    def engine(kind):
        host = p.locator('[data-engine3d="' + kind + '"]')
        host.scroll_into_view_if_needed()
        expect(host).to_have_attribute("data-engine-ready", "true", timeout=25000)
        canvas = host.locator("canvas")
        check(canvas.evaluate("""c=>{const gl=c.getContext('webgl2');
            return !!gl && !gl.isContextLost() && gl.drawingBufferWidth>80 && gl.drawingBufferHeight>80}"""),
              "Canvas WebGL2 absent")
        if kind == "fiche":
            first = canvas.screenshot()
            canvas.press("ArrowLeft")
            press(p.locator("#app [data-engine-action=in]"))
            layout("Zoom")
            check(first != canvas.screenshot(), "Moteur 3D immobile")
            press(p.locator("#app [data-engine-action=reset]"))
        layout(kind)

    log("Accueil, moteur 3D et pages publiques")
    r = p.goto(a.base + "/", wait_until="domcontentloaded")
    check(r.status == 200 and "text/html" in r.headers.get("content-type", "") and p.url.startswith(a.base + "/"),
          "Origine ou HTML inattendu")
    p.locator("[data-page=mission]").wait_for()
    engine("hero")
    if a.phase == "before":
        check(set(PUBLIC) <= set(p.locator("[data-page]").evaluate_all("els=>els.map(e=>e.dataset.page)")),
              "Page publique manquante")
        for path in PUBLIC:
            navigate(path)
            if path in ("technique/modeles", "technique/resultats"):
                # Chrome conserve le focus du bouton : les flèches doivent encore changer de page.
                tab = p.locator('[data-page="' + path + '"] [data-switch]:visible').nth(1)
                press(tab)
                tab.focus()
                p.keyboard.press("ArrowRight")
                expected = PUBLIC[PUBLIC.index(path) + 1]
                expect(p.locator('[data-page="' + expected + '"]')).to_be_visible()
                p.keyboard.press("ArrowLeft")
                initial = p.locator('[data-page="' + path + '"] [data-default-tab]')
                attribute = "aria-selected" if initial.get_attribute("role") == "tab" else "aria-pressed"
                expect(initial).to_have_attribute(attribute, "true")
            if path == "recherche":
                engine("inspect")
                press(p.locator('[data-switch="parts"][data-choice="03"]:visible').first)
                expect(p.locator('[data-engine-action=explode]:visible').first).to_have_attribute("aria-pressed", "true")
            if path == "technique/resultats":
                download("scores", b"RMSE")
            if path in ("demo/entretien", "demo/valeur"):
                scene = path.split("/")[1]
                log("Calcul public " + scene)
                press(p.locator('[data-reveal="' + scene + '"]:visible').first)
                panel = p.locator("[data-scene]:visible")
                expect(panel).to_have_class(re.compile("revealed"), timeout=80000)
                check(all(k in predictions for k in EXAMPLES[scene]), "Deux calculs API attendus")
                if scene == "entretien":
                    # Dashboard en temps réel : au dernier vol, 18,3 vols prédits et alerte rouge.
                    expect(panel.locator(".revealHdr")).to_contain_text("Suivi en temps réel")
                    press(panel.locator('[data-live="end"]'))
                    expect(panel.locator("[data-out=live-pred]")).to_have_text("18,3")
                    expect(panel.locator("[data-out=live-banner]")).to_have_class(re.compile("on"))
                    # Étapes du calcul au dernier vol : moyenne des 5 LSTM, règle d'alerte.
                    press(panel.locator('[data-detail="behindOn"]'))
                    expect(panel.locator("[data-out=sb-4]")).to_have_text("18,3 vols restants")
                    expect(panel.locator("[data-out=sb-5]")).to_have_text("18,3 ≤ 30 : alerte")
                    layout(path + " · ce qui se passe derrière")
                    # Graphique SHAP en cascade, estimation XGBoost de 19,2 vols.
                    press(panel.locator('[data-detail=""]'))
                    expect(panel.locator("[data-out=shap-svg]")).to_contain_text("19,2 vols")
                else:
                    # Comparaison A / B : vie restante en %, valeur marchande, écart de prix.
                    expect(panel.locator("[data-out=A-share]")).to_have_text("6 %")
                    expect(panel.locator("[data-out=B-share]")).to_have_text("38 %")
                    expect(panel.locator("[data-out=B-real]")).to_have_text("39 %")
                    expect(panel.locator("[data-out=A-price]")).to_have_text("3,05 M€")
                    expect(panel.locator("[data-out=B-price]")).to_have_text("4,53 M€")
                    expect(panel.locator("[data-out=gap-price]")).to_have_text("1,48 M€")
                    # Rapport qualité-prix : 3,05 M€ ÷ 6 et 4,53 M€ ÷ 38, soit 4 fois moins cher pour B.
                    expect(panel.locator("[data-out=A-ratio]")).to_have_text("508 k€")
                    expect(panel.locator("[data-out=B-ratio]")).to_have_text("119 k€")
                    expect(panel.locator("[data-out=qp-verdict]")).to_have_text("Moteur B : 4 fois moins cher par % de vie restante.")
                layout(path)
        navigate("mission")
    log("Lien espace client et authentification")
    press(p.locator(".clientAccess:visible").first)
    app = p.locator("#app")
    expect(app).to_contain_text("Se connecter", timeout=60000)
    action("gate:register")
    expect(app).to_contain_text("Créer mon compte")
    layout("Inscription")
    if a.phase == "before":
        action("gate:login")
        for field in ("email", "password"):
            p.locator('#app input[name="' + field + '"]').fill(a.bag["A"][field])
        press(p.locator("#app button[type=submit]"))
    else:
        key, value = a.bag["cookie"]
        ctx.add_cookies([dict(name=key, value=value, url=a.base + "/", httpOnly=True,
                              secure=a.base.startswith("https:"), sameSite="Strict")])
        p.reload(wait_until="domcontentloaded")
    expect(app).to_contain_text(REG, timeout=60000)
    expect(app).to_contain_text("Espace privé")
    layout("Tableau de bord")
    log("Fiches, rendu 3D interactif et exports")
    navigate("app/moteurs")
    expect(app).to_contain_text(DATA.name)
    download("export:catalogue", b"QA-MAN")
    check(download("original:0", b"AP-301") == PAYLOAD, "Fichier source modifié")
    key = a.bag["key"]
    action("to:moteur/" + key)
    expect(app).to_contain_text("Vol 102")
    engine("fiche")
    download("readings", b"102;releve")
    action("to:diagnostic/" + key)
    expect(app).to_contain_text("Diagnostic")
    download("export:shap", b"S11")
    layout("SHAP")
    log("Pages privées et exports des coûts et des valeurs")
    for path in PRIVATE:
        navigate("app/" + path)
        if path == "ajouter":
            action("mode:manual")
            expect(app).to_contain_text("Saisir les mesures")
            layout("Manuel")
            action("mode:csv")
            expect(app).to_contain_text("Télécharger l’exemple")
            layout("Import")
        if path == "budget":
            check(b"32500" in download("export:budget", b"1250"), "Budget")
        if path == "finances":
            download("export:finances", b"QA-NEW")
    if a.phase == "before":
        log("Déconnexion de la seule session du navigateur")
        press(app.locator('.region [data-ae="logout"]'))
        expect(app).to_contain_text("Se connecter", timeout=30000)
    layout("Fin du parcours")
    print("OK Chrome", name, a.phase, "· aucun débordement ni erreur détectés", flush=True)
    ctx.close()


def main():
    a = options(ui=True)
    check("cookie" in a.bag, "Phase API before requise")
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True, args=["--enable-unsafe-swiftshader"])
        try:
            for viewport in ("desktop", "mobile"):
                if a.viewport in ("both", viewport):
                    visit(browser, a, viewport == "mobile")
        finally:
            browser.close()


if __name__ == "__main__":
    run(main)
