"""Navigation mobile, parcours guidé et indisponibilité du réseau sur la base de recette."""
from playwright.sync_api import sync_playwright,expect
from pathlib import Path
import re
BASE='http://127.0.0.1:8766/'
TMP=Path(__file__).resolve().parents[1]/'web'/'.qa'
TMP.mkdir(exist_ok=True)
with sync_playwright() as pw:
 b=pw.chromium.launch(channel='chrome',headless=True,args=['--enable-unsafe-swiftshader'])
 ctx=b.new_context(viewport={'width':390,'height':844},has_touch=True,is_mobile=True,accept_downloads=True)
 p=ctx.new_page()
 p.set_default_timeout(10000)
 errors=[]
 p.on('pageerror',lambda e: errors.append(str(e)))
 def no_overflow():
  assert not errors,errors
  assert p.evaluate("document.documentElement.scrollWidth-window.innerWidth")<=1,p.url
 def click(cmd):
  p.locator('[data-ae="'+cmd+'"]:visible').first.tap()
 def check(label):
  expect(p.locator('#app')).to_contain_text(label,timeout=14000)
  no_overflow()
 p.goto(BASE)
 for name in p.locator('[data-page]').evaluate_all('(nodes)=>nodes.map(n=>n.dataset.page)'):
  p.evaluate("s=>go(s)",name)
  p.locator('[data-page="'+name+'"]').wait_for()
  p.wait_for_timeout(80)
  no_overflow()
  print(name)
 p.locator('.clientAccess:visible').first.tap();check('Se connecter')
 click('demo:aerolease');check('Catalogue AeroLease')
 p.locator('.engine-tile').first.tap();check('Derniers vols')
 p.locator('[data-engine3d=fiche] canvas').wait_for()
 p.wait_for_timeout(700)
 p.screenshot(path=str(TMP/'mobile-lease.png'))
 click('menu');p.locator('.rail [data-ae="to:moteurs"]').tap();click('to:ajouter');check('Catalogue des moteurs')
 p.locator('[data-find=stock]').fill('CFM');assert p.locator('.prodcard:visible').count()==4
 click('pick:LEAP-1A');check('Attribuée automatiquement');click('dismiss');click('mode:csv');check('Télécharger l’exemple');click('mode:manual');check('Remplir avec un exemple');click('mexample');check('200 vols');click('mode:csv');check('Télécharger l’exemple')
 with p.expect_download() as downloaded:click('example')
 assert len(downloaded.value.path().read_bytes())>100
 p.evaluate('go("guide")')
 p.locator('.quick[href="#app/flotte/skyway"]').tap();check('F-SKYA')
 click('menu');click('logout');check('Se connecter')
 p.route('**/api/session',lambda rt:rt.abort())
 p.reload();check('Connexion au service interrompue')
 p.unroute('**/api/session');click('retry');check('Se connecter')
 print('Mobile checks passed',errors)
 b.close()
