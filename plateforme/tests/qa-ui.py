"""Parcours navigateur sur serveur de recette, jamais sur la base de livraison."""
import sys,time,secrets,re
from pathlib import Path
from playwright.sync_api import sync_playwright,expect
BASE='http://127.0.0.1:8766/'
TMP=Path(__file__).resolve().parents[1]/'web'/'.qa'
TMP.mkdir(exist_ok=True)
with sync_playwright() as pw:
 b=pw.chromium.launch(channel='chrome',headless=True,args=['--enable-unsafe-swiftshader'])
 ctx=b.new_context(viewport={'width':1440,'height':920},accept_downloads=True,reduced_motion='reduce')
 p=ctx.new_page();p.set_default_timeout(5000);expect.set_options(timeout=12000)
 errors=[]
 p.on('pageerror',lambda e: (errors.append(str(e)),print('PAGEERROR',e)))
 p.on('console',lambda msg:print('CONSOLE',msg.text[:250]) if msg.type=='error' else None)
 p.on('response',lambda r:print('HTTP',r.status,r.url) if r.status>=400 else None)
 def snap(name):
  p.wait_for_timeout(280);p.screenshot(path=str(TMP/(name+'.png')))
 def wait():
  p.wait_for_timeout(80)
  p.locator('.activity-line').first.wait_for(state='detached',timeout=25000)
  assert not errors,errors
  assert p.evaluate("document.documentElement.scrollWidth-window.innerWidth")<=1,p.url
 def route(h):
  print(h);p.evaluate("r=>go(r)",h);wait()
 def click(action):
  print(action)
  p.locator('[data-ae="'+action+'"]:visible').first.click(); wait()
 def fill(name,s):
  p.locator('[name="'+name+'"]:visible').first.fill(str(s))
 def check(t):
  expect(p.locator('#app')).to_contain_text(t)
 def submit():
  p.locator('button[type=submit]:visible').last.click();wait()
 def download(k):
  with p.expect_download(timeout=12000) as info:click(k)
  return info.value.path().read_bytes()
 def visit(url):
  p.goto(BASE+'#'+url);wait()
 try:
  visit('app/accueil');check('Se connecter');snap('login')
  if 'public' in sys.argv:
   for name in ['entretien','valeur']:
    route('demo/'+name);p.locator('[data-reveal]:visible').first.click()
    expect(p.locator('[data-scene]:visible')).to_have_class(re.compile('revealed'));snap(name)
   route('app/accueil')
  if 'private' in sys.argv:
   click('gate:register')
   email='check'+secrets.token_hex(4)+'@example.test'
   for k,v in dict(company='Test Aviation',name='Pilote test',email=email,password='aero-test-123').items():fill(k,v)
   submit();check('Votre premier moteur');snap('empty')
   click('to:ajouter');snap('purchase')
   search=p.locator('[data-find=stock]');search.fill('LEAP 1A');assert p.locator('.product:visible').count()==1
   search.fill('Boeing');assert p.locator('.product:visible').count()==3
   search.fill('aucun');check('Aucun modèle trouvé');click('clearstock');p.locator('.product:visible').first.click();fill('ref','AP-01');submit();check('En attente du premier vol');snap('new')
   click('step:1');check('Vol 1 · dernier relevé reçu');click('modal:edit');fill('price','12345678');submit();check('12 345 678')
   assert download('readings')
   route('demo/entretien');route('app/avant-vol/demonstration');check('Rester sur mon compte');click('to:accueil');check('AP-01')
   click('to:moteurs');click('to:ajouter');click('mode:manual');fill('ref','AP-02');fill('sn','SN-102')
   p.select_option('select[name=ds]','2');p.select_option('select[name=profile]','2-10');fill('altitude',11000);snap('manual');submit()
   check('Vol 100 · dernier relevé reçu');click('to:avions');click('modal:addplane');fill('registration','F-AP01');submit();check('F-AP01')
   click('assign:0');p.select_option('select[name=left]',index=1);submit()
   p.locator('[data-ae^="fly:"]').first.click();wait();check('101 vols');check('2 vols');snap('plane')
   click('paircheck:0');check('Contrôle de F-AP01');click('dismiss');click('plane:0');click('modal:addflight');submit();check('2 vols')
   click('to:maintenance');click('modal:intervention');fill('title','Contrôle');submit();check('Contrôle');click('ticket:0');submit();check('Validée')
   click('to:moteurs');click('to:ajouter');click('mode:csv');data=download('example')
   p.locator('input[type=file]').set_input_files({'name':'test.csv','mimeType':'text/csv','buffer':data});submit();check('test.csv')
   assert download('original:0')==data
   click('findimport:0');p.locator('.engine-tile').first.click();wait();click('step:2');click('modal:reset');submit();assert download('original:0')==data
   click('logout');check('Se connecter');fill('email',email);fill('password','aero-test-123');submit();check('F-AP01');click('to:moteurs');check('test.csv');click('logout');check('Se connecter')
  click('demo:skyway');check('Vue d’ensemble');snap('dashboard')
  click('to:reglages');click('modal:restore');submit();check('Vue d’ensemble')
  click('to:moteurs');snap('motors');click('to:moteur/4-103');check('9,3');snap('engine')
  p.locator('[data-engine3d=fiche] canvas').wait_for()
  click('predict');check('9,3318');click('dismiss');click('replay');check('Relecture du vol 125');click('latest')
  p.locator('[data-history]').press('ArrowLeft');check('Relecture du vol 144');click('to:diagnostic/4-103');check('Vol 144');click('latest');check('Vol 145');click('to:moteur/4-103')
  p.locator('[data-engine3d=fiche] canvas').press('ArrowLeft')
  p.locator('#app [data-engine-action=in]').click();p.locator('#app [data-engine-action=reset]').click()
  click('step:1');check('Vol 146');click('step:2');check('Vol 148')
  click('play');check('Vol 149');click('play')
  click('modal:reset');submit();check('Vol 145')
  click('to:diagnostic/4-103');check('S11');snap('shap');assert b'S11' in download('export:shap')
  click('to:avant-vol');click('check');check('S11 à vérifier');snap('check');assert b'S11' in download('export:controle')
  click('modal:inspect');click('mechanic:review');click('modal:inspect');click('mechanic:confirm');click('to:pieces');click('modal:order');submit();check('Commande préparée');download('export:demande')
  click('to:vols');download('export:planning');click('modal:addflight');submit();check('14 vols')
  click('to:maintenance');click('modal:request');submit();click('modal:review');click('revise');click('modal:request');submit();click('modal:review')
  for box in p.locator('dialog input[type=checkbox]').all():box.check()
  submit();check('Créneau validé');download('export:inspection');click('to:budget');download('export:budget');click('to:finances');download('export:finances')
  p.reload();check('Valeur cumulée');click('to:pieces');check('Commande préparée')
  for width in [390,820,1024]:
   p.set_viewport_size(dict(width=width,height=844))
   for name in ['flotte','moteurs','moteur/4-103','diagnostic/4-103','ajouter','avant-vol','reglages','maintenance','vols','avions','pieces','finances','comparateur','historique','budget','alertes']:
    route('app/'+name)
    if width==390 and name in ['moteur/4-103','moteurs','flotte','ajouter']:snap('mobile-'+name.replace('/','-'))
  p.set_viewport_size(dict(width=1440,height=920));route('app/reglages');click('modal:client');click('demo:aerolease');check('Catalogue AeroLease');snap('lease');click('to:comparateur');check('Écart de valeur');click('to:finances');click('price:4')
  assert not errors,errors
  print('All checks passed')
 except:
  print(p.locator('#app').inner_text()[:2500]);snap('error');raise
 finally:b.close()
